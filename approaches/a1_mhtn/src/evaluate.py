"""A1 MHTN — évaluation walk-forward purgée sur DEV : entraînement par fold (train), early
stopping (valid), prédictions test → portefeuille → backtest juge."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from approaches.a1_mhtn.src.dataset import Panel, build_samples, weights_from_scores
from approaches.a1_mhtn.src.train import predict, train_model
from socle.config import BARS_PER_YEAR, DEV_END
from socle.costs import CostModel
from socle.engine import run_backtest
from socle.metrics import summarize
from socle.walkforward import purged_folds

ROOT = Path(__file__).resolve().parents[3]


def load_closes(tf: str, root: Path = ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(root / f"data/panels/fx_{tf}.parquet", columns=["ts", "symbol", "close", "spread_bps"])
    p = p[p["ts"] <= DEV_END].copy()
    p["ts"] = p["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    closes = p.pivot(index="ts", columns="symbol", values="close").sort_index()
    spread = p.pivot(index="ts", columns="symbol", values="spread_bps").sort_index()
    return closes, spread


def _std_y5(*arrs: np.ndarray, ref: np.ndarray | None = None):
    """Standardise L5 par horizon avec les stats du train (ref), winsorise ±3."""
    ref = arrs[0] if ref is None else ref
    mu = np.nanmean(ref, axis=0)
    sd = np.nanstd(ref, axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return [np.clip((a - mu) / sd, -3.0, 3.0).astype(np.float32) for a in arrs]


def run_fold(panel: Panel, closes: pd.DataFrame, spread: pd.DataFrame, fold, cfg: dict) -> dict:
    dates = panel.dates
    T = int(cfg["T"])
    stride = int(cfg["stride"])
    tr = build_samples(panel, dates[fold.i_train][::stride], T)
    va = build_samples(panel, dates[fold.i_valid][::stride], T)
    te = build_samples(panel, dates[fold.i_test][::stride], T)

    keep = np.isfinite(tr.Y1).any(axis=1)
    tr_x, tr_y1, tr_y3, tr_y5 = tr.X[keep], tr.Y1[keep], tr.Y3[keep], tr.Y5[keep]
    y5_tr, y5_va, _ = _std_y5(tr_y5, va.Y5, te.Y5)
    y1_tr = np.clip(tr_y1, -3.0, 3.0).astype(np.float32)
    y1_va = np.clip(va.Y1, -3.0, 3.0).astype(np.float32)

    model, hist = train_model(tr_x, y1_tr, tr_y3, y5_tr, va.X, y1_va, va.Y3, y5_va, panel.horizons, cfg)
    pred = predict(model, te.X)
    h_idx = panel.horizons.index(int(cfg["h_star"]))
    scores = pred["l1"][:, h_idx]
    sd_te = dates[fold.i_test][::stride]
    w = weights_from_scores(sd_te, panel.symbols, te.d, te.sym, scores)

    idx = pd.DatetimeIndex(dates[fold.i_test])
    w_full = w.reindex(idx, method="ffill").fillna(0.0)[closes.columns]
    c = closes.reindex(idx)
    s = spread.reindex(idx)
    r1 = run_backtest(w_full, c, s, CostModel(mult=1.0))
    r2 = run_backtest(w_full, c, s, CostModel(mult=2.0))
    m = summarize(r1.returns, r1.turnover, BARS_PER_YEAR[panel.tf], n_trials=1)
    m["sharpe_x2"] = summarize(r2.returns, r2.turnover, BARS_PER_YEAR[panel.tf], n_trials=1)["sharpe"]
    m["gross_sharpe"] = summarize(r1.gross, None, BARS_PER_YEAR[panel.tf], n_trials=1)["sharpe"]
    m["fees_bps_bar"] = float(r1.fees.mean() * 1e4)
    m["fold"] = int(fold.i_test[0])
    return {
        "metrics": m,
        "returns": r1.returns,
        "returns_x2": r2.returns,
        "turnover": r1.turnover,
        "gross": r1.gross,
        "fees": r1.fees,
        "history": hist,
    }


def run_walkforward(
    panel: Panel, closes: pd.DataFrame, spread: pd.DataFrame, cfg: dict, n_trials: int = 1, max_folds: int | None = None
) -> dict:
    folds = purged_folds(pd.DatetimeIndex(panel.dates), h=max(panel.horizons))
    if max_folds is not None:
        folds = folds[:max_folds]
    rets, rets2, turns, grosses, feess, per_fold, hist_all = [], [], [], [], [], [], []
    for fold in folds:
        r = run_fold(panel, closes, spread, fold, cfg)
        rets.append(r["returns"])
        rets2.append(r["returns_x2"])
        turns.append(r["turnover"])
        grosses.append(r["gross"])
        feess.append(r["fees"])
        per_fold.append(r["metrics"])
        hist_all.append(r["history"])
    ret = pd.concat(rets).sort_index()
    ret2 = pd.concat(rets2).sort_index()
    turn = pd.concat(turns).sort_index()
    ppy = BARS_PER_YEAR[panel.tf]
    m = summarize(ret, turn, ppy, n_trials=n_trials)
    m["sharpe_x2"] = summarize(ret2, turn, ppy, n_trials=n_trials)["sharpe"]
    m["vol_ann"] = float(ret.std() * np.sqrt(ppy))
    m["gross_sharpe"] = summarize(pd.concat(grosses).sort_index(), None, ppy, n_trials=n_trials)["sharpe"]
    m["fees_bps_bar"] = float(pd.concat(feess).mean() * 1e4)
    return {"metrics": m, "folds": per_fold, "history": hist_all, "n_folds": len(folds), "returns": ret}
