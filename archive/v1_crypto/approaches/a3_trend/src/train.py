"""Entrainement A3 : un modele LSTM par fold walk-forward, perte Sharpe differentiable."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from .features import SEQ_LEN, build_sequences
from .loss import COST_RATE, TURNOVER_PENALTY, dv_sharpe_loss
from .model import DeepMomentumNet, scatter_scores, scores_to_weights


@dataclass
class HP:
    hidden: int = 32
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-5
    dropout: float = 0.1
    grad_clip: float = 1.0
    cost_rate: float = COST_RATE
    turnover_penalty: float = TURNOVER_PENALTY
    seq_len: int = SEQ_LEN
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def _to_tensors(seq: dict, feats, t0: int, t1: int, device: torch.device):
    x = torch.from_numpy(seq["x"]).to(device)
    t_idx = torch.from_numpy(seq["t_idx"]).to(device)
    s_idx = torch.from_numpy(seq["s_idx"]).to(device)
    elig = torch.from_numpy(feats.elig[t0:t1].astype(np.float32)).to(device)
    fwd = torch.from_numpy(feats.fwd[t0:t1].astype(np.float32)).to(device)
    fund = torch.from_numpy(feats.fund[t0:t1].astype(np.float32)).to(device)
    return x, t_idx, s_idx, elig, fwd, fund


def train_fold(feats, trs: int, tre: int, hp: HP, seed: int,
               device: torch.device) -> tuple[DeepMomentumNet, list[tuple[float, float]]]:
    """Entraine un LSTM sur la fenetre [trs, tre) avec la perte Sharpe differentielle."""
    seq = build_sequences(feats.X, feats.elig, feats.ready, trs, tre, hp.seq_len)
    T, S = seq["T"], seq["S"]
    if seq["x"].shape[0] == 0:
        raise ValueError(f"aucune sequence active dans [{trs}, {tre})")
    x, t_idx, s_idx, elig, fwd, fund = _to_tensors(seq, feats, trs, tre, device)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = DeepMomentumNet(n_features=feats.X.shape[-1], hidden=hp.hidden,
                            dropout=hp.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)

    history: list[tuple[float, float]] = []
    model.train()
    for _ in range(int(hp.epochs)):
        opt.zero_grad(set_to_none=True)
        scores = model(x)
        scores_ts = scatter_scores(scores, t_idx, s_idx, T, S)
        loss, info = dv_sharpe_loss(scores_ts, elig, fwd, fund,
                                    cost_rate=hp.cost_rate,
                                    turnover_penalty=hp.turnover_penalty)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(hp.grad_clip))
        opt.step()
        history.append((float(loss.detach().cpu()), float(info["sharpe"].cpu())))
    return model, history


@torch.no_grad()
def predict_fold(model: DeepMomentumNet, feats, tes: int, tee: int, device: torch.device,
                 seq_len: int = SEQ_LEN) -> np.ndarray:
    """Poids (T, S) pour les dates [tes, tee), calcules a partir des seules features <= t."""
    seq = build_sequences(feats.X, feats.elig, feats.ready, tes, tee, seq_len)
    T, S = seq["T"], seq["S"]
    out = np.zeros((T, S), dtype=np.float32)
    if seq["x"].shape[0] == 0:
        return out
    model.eval()
    x = torch.from_numpy(seq["x"]).to(device)
    t_idx = torch.from_numpy(seq["t_idx"]).to(device)
    s_idx = torch.from_numpy(seq["s_idx"]).to(device)
    elig = torch.from_numpy(feats.elig[tes:tee].astype(np.float32)).to(device)
    scores = model(x)
    scores_ts = scatter_scores(scores, t_idx, s_idx, T, S)
    w = scores_to_weights(scores_ts, elig)
    return w.detach().cpu().numpy().astype(np.float32)
