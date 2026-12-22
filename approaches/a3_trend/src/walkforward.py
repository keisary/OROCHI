"""Walk-forward purge A3 : train 365 / test 90 / embargo 7, un LSTM par fold."""
from __future__ import annotations

import numpy as np
import torch

from socle.backtest.walkforward import purged_splits

from .features import Features
from .train import HP, predict_fold, train_fold

TRAIN, TEST, EMBARGO = 365, 90, 7


def oos_mask(n: int, train: int = TRAIN, test: int = TEST, embargo: int = EMBARGO) -> np.ndarray:
    m = np.zeros(int(n), dtype=bool)
    for _ts, _te, ss, se in purged_splits(int(n), int(train), int(test), int(embargo)):
        m[ss:se] = True
    return m


def run_walkforward(feats: Features, hp: HP | None = None,
                    device: torch.device | None = None,
                    verbose: bool = True) -> tuple[np.ndarray, list[dict]]:
    """Retourne poids (T, S) complets (0 hors fenetres test) et infos par fold."""
    if hp is None:
        hp = HP()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T_total, S = feats.T, feats.S
    weights = np.zeros((T_total, S), dtype=np.float32)
    folds: list[dict] = []
    for k, (trs, tre, tes, tee) in enumerate(purged_splits(T_total, TRAIN, TEST, EMBARGO)):
        model, hist = train_fold(feats, trs, tre, hp, hp.seed + k, device)
        w_test = predict_fold(model, feats, tes, tee, device, hp.seq_len)
        weights[tes:tee] = w_test
        last_loss, last_sharpe = hist[-1] if hist else (float("nan"), float("nan"))
        folds.append({
            "fold": k,
            "train": [int(trs), int(tre)],
            "test": [int(tes), int(tee)],
            "n_test_days": int(tee - tes),
            "train_last_loss": last_loss,
            "train_last_sharpe": last_sharpe,
            "test_abs_weight_sum_mean": float(np.abs(w_test).sum(axis=1).mean()),
        })
        if verbose:
            print(f"[fold {k:02d}] train [{trs},{tre}) test [{tes},{tee}) "
                  f"train_sharpe={last_sharpe:.2f} |w|_1_test={folds[-1]['test_abs_weight_sum_mean']:.2f}",
                  flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return weights, folds
