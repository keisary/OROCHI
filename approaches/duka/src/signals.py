"""Signaux causaux DUKA : rendements multi-horizons, signe, z-score, vol EWMA.

Toutes les features à la date t n'utilisent que des closes <= t (close_ff).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 21, 63, 126, 252)
MAIN_HORIZONS = (5, 21, 63, 126, 252)
PERIODS = 252


def horizon_returns(close_ff: pd.DataFrame, horizons=HORIZONS) -> dict[int, pd.DataFrame]:
    return {int(h): close_ff.pct_change(int(h), fill_method=None) for h in horizons}


def ewma_vol(rets: pd.DataFrame, span: int = 63, min_periods: int = 42,
             floor: float = 0.04, cap: float = 0.80, periods: int = PERIODS) -> pd.DataFrame:
    r = rets.fillna(0.0)
    v = r.ewm(span=int(span), min_periods=int(min_periods), adjust=False).std() * np.sqrt(periods)
    return v.clip(lower=floor, upper=cap)


def sign_score(rets_h: dict[int, pd.DataFrame], horizons=MAIN_HORIZONS) -> pd.DataFrame:
    """Moyenne des signes des rendements passés sur les horizons retenus."""
    hs = [int(h) for h in horizons if int(h) in rets_h]
    acc = None
    for h in hs:
        r = rets_h[h]
        s = (r > 0).astype(float) - (r < 0).astype(float)
        acc = s if acc is None else acc + s
    if acc is None:
        raise ValueError("aucun horizon disponible")
    return (acc / float(len(hs))).clip(-1.0, 1.0)


def zscore_score(rets_h: dict[int, pd.DataFrame], sigma: pd.DataFrame,
                 horizons=MAIN_HORIZONS, cap: float = 2.0) -> pd.DataFrame:
    """Moyenne des rendements passés standardisés par vol (z borné ±cap, ramené à ±1)."""
    hs = [int(h) for h in horizons if int(h) in rets_h]
    acc = None
    for h in hs:
        scale = sigma * np.sqrt(float(h) / float(PERIODS))
        z = (rets_h[h] / scale).replace([np.inf, -np.inf], np.nan).clip(-cap, cap).fillna(0.0)
        z = z / float(cap)
        acc = z if acc is None else acc + z
    if acc is None:
        raise ValueError("aucun horizon disponible")
    return (acc / float(len(hs))).clip(-1.0, 1.0)


def demean_signal(signal: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """Centre le signal par date sur les instruments éligibles (dollar-neutre transverse)."""
    s = signal.where(eligible)
    mean = s.mean(axis=1)
    out = signal.sub(mean, axis=0)
    return out.fillna(0.0).clip(-1.0, 1.0)


def apply_stop(signal: pd.DataFrame, rets_h: dict[int, pd.DataFrame], horizon: int = 21,
               threshold: float = 0.10) -> pd.DataFrame:
    """Stop-loss sur instrument : annule la position si le move 21 j adverse > seuil."""
    r = rets_h[int(horizon)].fillna(0.0)
    direction = (signal > 0).astype(float) - (signal < 0).astype(float)
    adverse = (direction * r) < -abs(float(threshold))
    return signal.mask(adverse, 0.0)


def xs_rank_score(rets_h: dict[int, pd.DataFrame], eligible: pd.DataFrame,
                  horizon: int = 252, quantile: float = 1.0 / 3.0) -> pd.DataFrame:
    """Momentum transverse : +1 tercile haut, -1 tercile bas du rendement passé."""
    r = rets_h[int(horizon)].where(eligible)
    pct = r.rank(axis=1, pct=True)
    out = pd.DataFrame(0.0, index=r.index, columns=r.columns)
    out = out.mask(pct >= 1.0 - float(quantile), 1.0)
    out = out.mask(pct <= float(quantile), -1.0)
    return out.where(eligible, 0.0)
