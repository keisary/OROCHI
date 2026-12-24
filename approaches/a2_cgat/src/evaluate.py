"""A2 CGAT — évaluation walk-forward purgée sur DEV : entraînement par fold (train), early
stopping (valid), prédictions test → portefeuille → backtest juge."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from approaches.a2_cgat.src.dataset import Panel3D, weights_from_dense
from approaches.a2_cgat.src.graph import build_graph
from approaches.a2_cgat.src.train import predict, train_model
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


def graph_for(panel: Panel3D) -> dict:
    return build_graph(panel.symbols, self_loops=True)


def _std_y5(y5_tr, y5_va, y5_te):
    mu = np.nanmean(y5_tr, axis=(0, 1))
    sd = np.nanstd(y5_tr, axis=(0, 1))
    sd = np.where(sd > 0, sd, 1.0)

    def f(a):
        return np.clip((a - mu) / sd, -3.0, 3.0).astype(np.float32)

    return f(y5_tr), f(y5_va), f(y5_te)


def run_fold(panel: Panel3D, closes: pd.DataFrame, spread: pd.DataFrame, fold, cfg: dict, graph: dict) -> dict:
    dates = panel.dates
    stride = int(cfg["stride"])
    i_tr, i_va, i_te = fold.i_train[::stride], fold.i_valid[::stride], fold.i_test[::stride]
    Xtr, Y1tr, Y3tr, Y5tr = panel.X[i_tr], panel.Y1[i_tr], panel.Y3[i_tr], panel.Y5[i_tr]
    Xva, Y1va, Y3va, Y5va = panel.X[i_va], panel.Y1[i_va], panel.Y3[i_va], panel.Y5[i_va]
    Xte = panel.X[i_te]

    keep = np.isfinite(Y1tr).any(axis=(1, 2))
    y5_tr, y5_va, _ = _std_y5(Y5tr[keep], Y5va, Y5va)
    y1_tr = np.clip(Y1tr[keep], -3.0, 3.0).astype(np.float32)
    y1_va = np.clip(Y1va, -3.0, 3.0).astype(np.float32)

    model, hist = train_model(
        Xtr[keep], y1_tr, Y3tr[keep], y5_tr, Xva, y1_va, Y3va, y5_va, graph["adj"], panel.horizons, cfg
    )
    pred = predict(model, Xte, graph["adj"])
    h_idx = panel.horizons.index(int(cfg["h_star"]))
    scores = pred["l1"][:, :, h_idx]
    w = weights_from_dense(dates[i_te], panel.symbols, scores, panel.M[i_te])

    idx = pd.DatetimeIndex(dates[fold.i_test])
    w_full = w.reindex(idx, method="ffill").fillna(0.0)[closes.columns]
    c = closes.reindex(idx)
    s = spread.reindex(idx)
    r1 = run_backtest(w_full, c, s, CostModel(mult=1.0))
    r2 = run_backtest(w_full, c, s, CostModel(mult=2.0))
    ppy = BARS_PER_YEAR[panel.tf]
    m = summarize(r1.returns, r1.turnover, ppy, n_trials=1)
    m["sharpe_x2"] = summarize(r2.returns, r2.turnover, ppy, n_trials=1)["sharpe"]
    m["gross_sharpe"] = summarize(r1.gross, None, ppy, n_trials=1)["sharpe"]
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
    panel: Panel3D,
    closes: pd.DataFrame,
    spread: pd.DataFrame,
    cfg: dict,
    n_trials: int = 1,
    max_folds: int | None = None,
) -> dict:
    graph = graph_for(panel)
    folds = purged_folds(pd.DatetimeIndex(panel.dates), h=max(panel.horizons))
    if max_folds is not None:
        folds = folds[:max_folds]
    rets, rets2, turns, grosses, feess, per_fold, hist_all = [], [], [], [], [], [], []
    for fold in folds:
        r = run_fold(panel, closes, spread, fold, cfg, graph)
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
