"""Évaluation d'un essai A4 : backtest walk-forward purgé + métriques S0."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits

from .panel import renormalize

TRAIN, TEST, EMBARGO = 365, 90, 7
BASE_COST = CostModel(taker_bps=5.0, slippage_bps=1.0)


def oos_mask(n: int, train: int = TRAIN, test: int = TEST,
             embargo: int = EMBARGO) -> np.ndarray:
    m = np.zeros(int(n), dtype=bool)
    for _ts, _te, ss, se in purged_splits(n, train, test, embargo):
        m[ss:se] = True
    return m


def evaluate_weights(weights: pd.DataFrame, closes: pd.DataFrame,
                     funding: pd.DataFrame | None, mask: np.ndarray,
                     n_trials: int) -> dict:
    """Backtest coûts x1 et x2 sur le même jeu de poids, métriques sur l'OOS."""
    w = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    w = renormalize(w)  # sécurité : |w|=1 chaque jour
    out = {}
    for mult in (1.0, 2.0):
        res = run_panel_backtest(w, closes, BASE_COST.scaled(mult),
                                 funding_daily=funding, n_trials=n_trials)
        r = res["returns"][mask]
        m = summarize_metrics(r, weights=w[mask], n_trials=n_trials)
        out[mult] = m
    m1, m2 = out[1.0], out[2.0]
    return {
        "n_periods": m1["n_periods"],
        "sharpe_oos": m1["sharpe"],
        "t": m1["t_stat"],
        "dsr": m1["dsr"],
        "max_dd": m1["max_drawdown"],
        "sharpe_x2": m2["sharpe"],
        "turnover": m1["turnover"],
        "total_return": m1["total_return"],
    }


def gate_checks(metrics: dict, baseline_sharpe: float = 0.80,
                baseline_t: float = 2.00) -> dict[str, bool]:
    """Seuils de survie COMMON.md (GO si et seulement si tous passent)."""
    return {
        "sharpe_ge_0.8": bool(metrics["sharpe_oos"] >= 0.8),
        "t_ge_2": bool(metrics["t"] >= 2.0),
        "dsr_ge_0.95": bool(metrics["dsr"] >= 0.95),
        "max_dd_lt_0.25": bool(metrics["max_dd"] < 0.25),
        "sharpe_x2_ge_0.8": bool(metrics["sharpe_x2"] >= 0.8),
        "beats_tsmom_30_sharpe": bool(metrics["sharpe_oos"] > baseline_sharpe),
        "beats_tsmom_30_t": bool(metrics["t"] > baseline_t),
    }
