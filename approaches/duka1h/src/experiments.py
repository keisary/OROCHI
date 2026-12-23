"""DUKA1H — construction des 23 configs pré-enregistrées et évaluation DEV.

Aucune évaluation n'est faite ici avant que les essais soient dans trials.jsonl
(voir `preregister_all.py`, exécuté avant ce module).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    FX_MAJORS, INDEX14, N_TRIALS_TOTAL, PERIODS_PER_YEAR, US_INDEX,
)
from .costs import daily_turnover, leg_cost_bps
from .data import WidePanel, daily_close
from .evaluate import (
    check_thresholds, compute_pnl, daily_sum, gross_hourly, nested_select, summarize,
)
from .risk import apply_daily_scale, vol_target_scale
from .weights import (
    w_buyhold, w_gao, w_overnight, w_overnight_intraday, w_session_momentum,
    w_tsmom_daily, w_weekend_short, w_xsmom,
)

TRADABLE_FX = [s for s in FX_MAJORS]


def tradable_symbols(wide: WidePanel) -> list[str]:
    sp = wide.spread_bps
    return [s for s in wide.symbols if s in sp.index and np.isfinite(sp.get(s, np.nan)) and sp.get(s, 0) > 0]


CURRENCIES = {
    "USD", "EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK",
    "DKK", "PLN", "HUF", "CZK", "MXN", "ZAR", "TRY", "SGD", "HKD", "CNH",
}


def fx_symbols(wide: WidePanel) -> list[str]:
    """Paires FX : 6 lettres, deux devises de CURRENCIES (hors crypto et métaux)."""
    return [s for s in tradable_symbols(wide)
            if len(s) == 6 and s.isalpha() and s[:3] in CURRENCIES and s[3:] in CURRENCIES]


def index_basket(wide: WidePanel) -> list[str]:
    return [s for s in INDEX14 if s in wide.symbols]


def us_basket(wide: WidePanel) -> list[str]:
    return [s for s in US_INDEX if s in wide.symbols]


def build_weights(wide: WidePanel) -> dict:
    """Poids horaires des 22 configs directes (E11 est dérivé par nested WF)."""
    fx = fx_symbols(wide)
    idx14 = index_basket(wide)
    us = us_basket(wide)
    majors = [s for s in TRADABLE_FX if s in wide.symbols]
    dc = daily_close(wide)
    W: dict[str, pd.DataFrame] = {}
    W["E01"] = w_buyhold(wide, "USA500.IDXUSD")
    W["E02"] = w_tsmom_daily(wide, idx14, 252, dclose=dc)
    W["E03"] = w_tsmom_daily(wide, tradable_symbols(wide), 252, dclose=dc)
    W["E04"] = w_overnight(wide, us, 1.0)
    W["E05"] = w_overnight(wide, us, 0.5)
    W["E06"] = w_overnight(wide, idx14, 0.5)
    W["E07"] = w_overnight_intraday(wide, us, 1.0)
    W["E08"] = w_overnight(wide, us, 0.5, cond="prev_intra_neg")
    W["E09"] = w_overnight(wide, us, 0.5, trend=200)
    # E10 : overnight 14 indices expo 0.5 + vol targeting 10 %
    base = w_overnight(wide, idx14, 0.5)
    gross_h = gross_hourly(base, wide)
    scale = vol_target_scale(daily_sum(gross_h, wide.ts), target=0.10, lam=0.94, cap=2.0, floor=0.04)
    W["E10"] = (apply_daily_scale(wide, base[0], scale), apply_daily_scale(wide, base[1], scale))
    W["E12"] = w_gao(wide, us, 1.0, mode="long_short")
    W["E13"] = w_gao(wide, us, 1.0, mode="long_only")
    W["E14"] = w_session_momentum(wide, majors, [6, 7], [8, 9, 10, 11, 12, 13, 14, 15], 1.0)
    W["E15"] = w_session_momentum(wide, majors, [12, 13], [14, 15, 16, 17, 18, 19], 1.0)
    W["E16"] = w_tsmom_daily(wide, fx, 1, dclose=dc)
    W["E17"] = w_tsmom_daily(wide, fx, 5, dclose=dc)
    W["E18"] = w_tsmom_daily(wide, idx14, 5, dclose=dc)
    W["E19"] = w_tsmom_daily(wide, fx, 1, sign_mult=-1.0, dclose=dc)
    W["E20"] = w_xsmom(wide, idx14, 5, 3, 3, rebal=5, dclose=dc)
    W["E21"] = w_xsmom(wide, fx, 21, 10, 10, rebal=5, dclose=dc)
    W["E22"] = w_weekend_short(wide, majors, 1.0)
    W["E23"] = w_overnight(wide, ["XAUUSD"], 1.0)
    return W


def evaluate_config(weights: pd.DataFrame, wide: WidePanel, cost_bps: pd.Series,
                    n_trials: int = N_TRIALS_TOTAL, stress: float = 2.0) -> dict:
    pnl = compute_pnl(weights, wide, cost_bps, mult=1.0)
    pnl_x2 = compute_pnl(weights, wide, cost_bps, mult=stress)
    m = summarize(pnl["daily_net"], pnl["turnover_day"], pnl["daily_gross"], pnl["daily_cost"], n_trials)
    m["sharpe_x2"] = float(summarize(pnl_x2["daily_net"], n_trials=n_trials)["sharpe"])
    m["max_drawdown_x2"] = float(summarize(pnl_x2["daily_net"], n_trials=n_trials)["max_drawdown"])
    m["checks"] = check_thresholds(m)
    return {
        "metrics": m,
        "daily_net": pnl["daily_net"],
        "daily_gross": pnl["daily_gross"],
        "daily_cost": pnl["daily_cost"],
        "turnover_day": pnl["turnover_day"],
    }


def run_all(wide: WidePanel, n_trials: int = N_TRIALS_TOTAL) -> dict:
    cost_bps = leg_cost_bps(wide.spread_bps)
    W = build_weights(wide)
    results: dict[str, dict] = {}
    for tid in sorted(W):
        r = evaluate_config(W[tid], wide, cost_bps, n_trials=n_trials)
        results[tid] = r["metrics"]
        results[tid]["_series"] = r

    # E11 : nested walk-forward parmi E04, E05, E06, E09
    names = ["E04", "E05", "E06", "E09"]
    daily = {k: results[k]["_series"]["daily_net"] for k in names}
    turnover = {k: results[k]["_series"]["turnover_day"] for k in names}
    nested = nested_select(daily, turnover, train=252, test=63, embargo=0)
    m11 = summarize(nested["daily"], nested["turnover"], n_trials=n_trials)
    # stress x2 approximé par : impossible de recalculer sans poids -> on rejoue via les poids
    # (les séries x2 par config sont recalculées puis splices avec les mêmes choix)
    daily_x2 = {}
    pnl_x2 = {}
    for k in names:
        w = W[k]
        p2 = compute_pnl(w, wide, cost_bps, mult=2.0)
        daily_x2[k] = p2["daily_net"]
    nested_x2 = nested_select(daily_x2, turnover, train=252, test=63, embargo=0)
    m11["sharpe_x2"] = float(summarize(nested_x2["daily"], n_trials=n_trials)["sharpe"])
    m11["max_drawdown_x2"] = float(summarize(nested_x2["daily"], n_trials=n_trials)["max_drawdown"])
    m11["checks"] = check_thresholds(m11)
    m11["nested"] = {
        "choices": nested["choices"], "counts": nested["counts"],
        "oos_start": nested["oos_start"], "n_oos_days": nested["n_oos_days"],
    }
    results["E11"] = m11

    # nettoyage des séries internes pour le JSON
    for tid, m in results.items():
        m.pop("_series", None)
    return {"results": results, "weights": W, "cost_bps": cost_bps}
