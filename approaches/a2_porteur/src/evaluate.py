"""Evaluation OOS des variantes A2 avec le juge OROCHI (socle backtest)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics

BASE_COST = CostModel(taker_bps=5.0, slippage_bps=1.0)
STRESS = (1.0, 1.5, 2.0)

# Seuils de survie OROCHI (COMMON.md ; S0 dev-only ts <= 2026-05-31, 2086 j OOS)
SHARPE_MIN = 0.8
T_MIN = 2.0
DSR_MIN = 0.95
MAXDD_MAX = 0.25
SHARPE_X2_MIN = 0.8
TSMOM_SHARPE = 0.741
TSMOM_T = 1.77
RANDOM_SHARPE = -0.239


def evaluate_variant(weights: pd.DataFrame, closes: pd.DataFrame,
                     funding_daily: pd.DataFrame | None, mask: np.ndarray,
                     n_trials: int, cost: CostModel | None = None) -> dict:
    """Backteste une variante (stress couts x1, x1.5, x2) et resume l'OOS.

    ``mask`` : masque boolen des periodes OOS (union des fenetres test).
    Retourne les metriques nettes OOS (Sharpe, t, DSR, maxDD, turnover) + rendements.
    """
    cost = cost or BASE_COST
    w = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    mask = np.asarray(mask, dtype=bool)
    out: dict = {}
    for mult in STRESS:
        res = run_panel_backtest(w, closes, cost.scaled(mult), funding_daily=funding_daily,
                                 n_trials=n_trials)
        r = res["returns"][mask]
        m = summarize_metrics(r, weights=w[mask], n_trials=n_trials)
        out[f"sharpe_x{mult:g}"] = float(m["sharpe"])
        out[f"t_x{mult:g}"] = float(m["t_stat"])
        if mult == 1.0:
            out.update({
                "n_periods": int(m["n_periods"]),
                "total_return": float(m["total_return"]),
                "sharpe": float(m["sharpe"]),
                "t_stat": float(m["t_stat"]),
                "max_drawdown": float(m["max_drawdown"]),
                "dsr": float(m["dsr"]),
                "turnover": float(m["turnover"]),
            })
            out["returns"] = r
    return out


def check_thresholds(m: dict) -> dict:
    """Verifie TOUS les seuils de survie (COMMON.md) ; renvoie le detail des checks."""
    checks = {
        "sharpe_ge_0.8": bool(m["sharpe"] >= SHARPE_MIN),
        "t_ge_2": bool(m["t_stat"] >= T_MIN),
        "dsr_ge_0.95": bool(m["dsr"] >= DSR_MIN),
        "max_dd_lt_0.25": bool(m["max_drawdown"] < MAXDD_MAX),
        "sharpe_x2_ge_0.8": bool(m["sharpe_x2"] >= SHARPE_X2_MIN),
        "beats_tsmom_30": bool(m["sharpe"] > TSMOM_SHARPE and m["t_stat"] > TSMOM_T),
        "beats_random_5_5": bool(m["sharpe"] > RANDOM_SHARPE),
    }
    return {"checks": checks, "pass": bool(all(checks.values()))}
