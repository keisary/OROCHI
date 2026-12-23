"""DUKA1H — modèle de coûts pré-enregistré (spread proxy médian DEV + slippage)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SLIPPAGE_BPS, SPREAD_FACTOR


def leg_cost_bps(spread_median_bps: pd.Series, slippage_bps: float = SLIPPAGE_BPS,
                 spread_factor: float = SPREAD_FACTOR, mult: float = 1.0) -> pd.Series:
    """Coût d'une jambe en bps : mult * (spread_factor * spread_bps + slippage_bps)."""
    c = float(spread_factor) * spread_median_bps.astype(float) + float(slippage_bps)
    return c * float(mult)


def hourly_cost(weights: pd.DataFrame, cost_bps: pd.Series) -> pd.Series:
    """Coût horaire = Σ_i |w_i,h - w_i,h-1| * c_i / 1e4 (w = 0 avant la 1re barre)."""
    w = weights.fillna(0.0).astype(float)
    dw = w.diff()
    if len(dw):
        dw.iloc[0] = w.iloc[0]
    c = cost_bps.reindex(w.columns).astype(float)
    if c.isna().any():
        missing = list(c.index[c.isna()])
        raise ValueError(f"coût manquant pour {missing[:5]}")
    return (dw.abs() * c.to_numpy()[None, :] / 1e4).sum(axis=1)


def daily_turnover(weights: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Σ_i |Δw_i,h| par heure, agrégé par jour UTC (somme)."""
    w = weights.fillna(0.0).astype(float)
    dw = w.diff().abs()
    if len(dw):
        dw.iloc[0] = w.iloc[0].abs()
    s = dw.sum(axis=1)
    return s.groupby(dates).sum()
