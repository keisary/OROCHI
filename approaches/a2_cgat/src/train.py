"""A2 CGAT — entraînement : perte multi-tâches masquée, AdamW, early stopping valid."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from approaches.a2_cgat.src.model import CGAT


def masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    m = torch.isfinite(pred) & torch.isfinite(target)
    if m.sum() == 0:
        return pred.sum() * 0.0
    return ((pred[m] - target[m]) ** 2).mean()


def masked_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    m = target >= 0
    if m.sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits[m], target[m].long())


def compute_loss(
    out: dict[str, torch.Tensor],
    y1: torch.Tensor,
    y3: torch.Tensor,
    y5: torch.Tensor,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
    H = y1.shape[-1]
    l1 = out["l1"].reshape(-1, H)
    l3 = out["l3"].reshape(-1, H, 3)
    l5 = out["l5"].reshape(-1, H)
    y1f = y1.reshape(-1, H)
    y3f = y3.reshape(-1, H)
    y5f = y5.reshape(-1, H)
    w1, w3, w5 = weights
    tot = torch.zeros((), dtype=y1f.dtype)
    for j in range(H):
        tot = (
            tot
            + w1 * masked_mse(l1[:, j], y1f[:, j])
            + w3 * masked_ce(l3[:, j], y3f[:, j])
            + w5 * masked_mse(l5[:, j], y5f[:, j])
        )
    return tot / H


def build_model(n_feat: int, n_inst: int, n_nodes: int, horizons: tuple[int, ...], cfg: dict) -> CGAT:
    torch.manual_seed(int(cfg["seed"]))
    return CGAT(
        n_feat,
        n_inst,
        n_nodes,
        horizons,
        d=int(cfg["d"]),
        heads=int(cfg["heads"]),
        layers=int(cfg["layers"]),
        dropout=float(cfg["dropout"]),
    )


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a))


def train_model(Xtr, Y1tr, Y3tr, Y5tr, Xva, Y1va, Y3va, Y5va, adj: np.ndarray, horizons: tuple[int, ...], cfg: dict):
    n_inst = int(Xtr.shape[1])
    n_feat = int(Xtr.shape[2])
    model = build_model(n_feat, n_inst, int(adj.shape[0]), horizons, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    bs = int(cfg.get("batch_dates", 64))
    weights = tuple(cfg.get("loss_weights", (1.0, 1.0, 1.0)))
    max_epochs = int(cfg.get("max_epochs", 10))
    patience = int(cfg.get("patience", 3))

    Xtr_t, Y1tr_t, Y3tr_t, Y5tr_t = _t(Xtr), _t(Y1tr), _t(Y3tr), _t(Y5tr)
    Xva_t, Y1va_t, Y3va_t, Y5va_t = _t(Xva), _t(Y1va), _t(Y3va), _t(Y5va)
    adj_t = torch.from_numpy(adj)
    g = torch.Generator().manual_seed(int(cfg["seed"]))

    hist: list[dict] = []
    best = {"val": float("inf"), "state": None, "epoch": -1}
    N = len(Xtr_t)
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(N, generator=g)
        tot, nb = 0.0, 0
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            out = model(Xtr_t[idx], adj_t)
            loss = compute_loss(out, Y1tr_t[idx], Y3tr_t[idx], Y5tr_t[idx], weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
            nb += len(idx)
        model.eval()
        with torch.no_grad():
            va = float(compute_loss(model(Xva_t, adj_t), Y1va_t, Y3va_t, Y5va_t, weights))
        hist.append({"epoch": ep, "train": tot / max(nb, 1), "valid": va})
        if va < best["val"]:
            best = {"val": va, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}, "epoch": ep}
        elif ep - best["epoch"] >= patience:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return model, hist


@torch.no_grad()
def predict(model: CGAT, X: np.ndarray, adj: np.ndarray, batch: int = 256) -> dict[str, np.ndarray]:
    model.eval()
    adj_t = torch.from_numpy(adj)
    l1, l3, l5 = [], [], []
    for i in range(0, len(X), batch):
        o = model(_t(X[i : i + batch]), adj_t)
        l1.append(o["l1"].numpy())
        l3.append(o["l3"].numpy())
        l5.append(o["l5"].numpy())
    return {"l1": np.concatenate(l1), "l3": np.concatenate(l3), "l5": np.concatenate(l5)}
