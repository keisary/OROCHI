"""Évaluation d'un jeu de poids selon le juge OROCHI (S0/COMMON) + critères OBJECTIVE v2."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import deflated_sharpe_ratio, sharpe, summarize_metrics
from socle.backtest.walkforward import purged_splits

TRAIN, TEST, EMBARGO = 365, 90, 7
BASE_COST = CostModel(taker_bps=5.0, slippage_bps=1.0)
ZERO_COST = CostModel(taker_bps=0.0, slippage_bps=0.0)
V0_TRIALS = 47  # total des essais v0 (a1 4 + a2 14 + a3 2 + a4 2 + a5 6 + a6 2 + a7 4 + a8 9 + a9 4)
TSMOM30_DEV_SHARPE = 0.741
TSMOM30_DEV_T = 1.77
RANDOM55_DEV_SHARPE = -0.239


def oos_mask(n: int, train: int = TRAIN, test: int = TEST, embargo: int = EMBARGO) -> np.ndarray:
    m = np.zeros(int(n), dtype=bool)
    for _ts, _te, ss, se in purged_splits(n, train, test, embargo):
        m[ss:se] = True
    return m


def subperiod_masks(dates_masked: pd.DatetimeIndex):
    b1 = pd.Timestamp("2022-06-01", tz="UTC")
    b2 = pd.Timestamp("2024-06-01", tz="UTC")
    return [dates_masked < b1, (dates_masked >= b1) & (dates_masked < b2), dates_masked >= b2]


def evaluate_weights(weights: pd.DataFrame, closes: pd.DataFrame,
                     funding: pd.DataFrame | None, mask: np.ndarray,
                     n_trials: int, dates=None, n_trials_cum: int | None = None) -> dict:
    """Backtest coûts ×1, ×2 (+ ×0 diagnostic) et métriques sur l'OOS (mask)."""
    w = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    if dates is None:
        dates = closes.index
    mask = np.asarray(mask, dtype=bool)
    out = {}
    for mult in (1.0, 2.0, 0.0):
        res = run_panel_backtest(w, closes, BASE_COST.scaled(mult), funding_daily=funding,
                                 n_trials=n_trials)
        r = res["returns"][mask]
        m = summarize_metrics(r, weights=w[mask], n_trials=n_trials)
        out[mult] = (m, r)
    m1, r1 = out[1.0]
    m2, _ = out[2.0]
    m0, _ = out[0.0]

    dm = pd.DatetimeIndex(dates)[mask]
    sp = [float(sharpe(r1.iloc[np.asarray(pm)])) for pm in subperiod_masks(dm)]
    yr = {}
    for y in sorted(set(dm.year)):
        sel = np.asarray(dm.year == y)
        yr[int(y)] = {"sharpe": round(float(sharpe(r1.iloc[sel])), 3),
                      "n": int(sel.sum()),
                      "ret": round(float((1.0 + r1.iloc[sel]).prod() - 1.0), 3)}

    n_cum = int(V0_TRIALS + n_trials) if n_trials_cum is None else int(n_trials_cum)
    dsr = float(m1["dsr"])
    dsr_cum = float(deflated_sharpe_ratio(r1, n_trials=n_cum))

    metrics = {
        "n_periods": int(m1["n_periods"]),
        "sharpe_oos": round(float(m1["sharpe"]), 4),
        "t": round(float(m1["t_stat"]), 4),
        "dsr": round(dsr, 4),
        "dsr_cum": round(dsr_cum, 4),
        "n_trials_cum": n_cum,
        "max_dd": round(float(m1["max_drawdown"]), 4),
        "sharpe_x2": round(float(m2["sharpe"]), 4),
        "t_x2": round(float(m2["t_stat"]), 4),
        "sharpe_gross": round(float(m0["sharpe"]), 4),
        "turnover": round(float(m1.get("turnover", 0.0)), 4),
        "total_return": round(float(m1["total_return"]), 4),
        "total_return_x2": round(float(m2["total_return"]), 4),
        "subperiod_sharpes": [round(x, 3) for x in sp],
        "n_subperiods_positive": int(sum(x > 0 for x in sp)),
        "yearly": yr,
    }
    gates = {
        "sharpe_ge_0.8": bool(m1["sharpe"] >= 0.8),
        "t_ge_2": bool(m1["t_stat"] >= 2.0),
        "dsr_ge_0.95": bool(dsr >= 0.95),
        "dsr_cum_ge_0.95": bool(dsr_cum >= 0.95),
        "max_dd_lt_0.25": bool(m1["max_drawdown"] < 0.25),
        "sharpe_x2_ge_0.8": bool(m2["sharpe"] >= 0.8),
        "turnover_le_1.0": bool(m1.get("turnover", 0.0) <= 1.0),
        "beats_tsmom_30": bool(m1["sharpe"] > TSMOM30_DEV_SHARPE),
        "beats_random_5_5": bool(m1["sharpe"] > RANDOM55_DEV_SHARPE),
        "robust_2of3_subperiods": bool(sum(x > 0 for x in sp) >= 2),
    }
    metrics["gates"] = gates
    metrics["go"] = bool(all(gates.values()))
    metrics["failed_gates"] = [k for k, v in gates.items() if not v]
    return metrics
