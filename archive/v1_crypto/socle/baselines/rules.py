"""Baselines OROCHI : equal_weight, nochange, tsmom, reversal, carry.

Toutes retournent un DataFrame de poids (index = dates, colonnes = symboles)
directement consommable par ``socle.backtest.engine.run_panel_backtest``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _pivot(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc="last")
            .sort_index().astype(float))


def _normalize(w: pd.DataFrame) -> pd.DataFrame:
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(den, axis=0).fillna(0.0)


def equal_weight(panel: pd.DataFrame) -> pd.DataFrame:
    closes = _pivot(panel, "close")
    w = closes.notna().astype(float)
    return w.div(w.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)


def nochange(panel: pd.DataFrame) -> pd.DataFrame:
    closes = _pivot(panel, "close")
    return pd.DataFrame(0.0, index=closes.index, columns=closes.columns)


def tsmom(panel: pd.DataFrame, lookback: int = 30) -> pd.DataFrame:
    closes = _pivot(panel, "close")
    mom = closes / closes.shift(int(lookback)) - 1.0
    return _normalize(np.sign(mom).fillna(0.0))


def reversal(panel: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    closes = _pivot(panel, "close")
    ret = closes / closes.shift(int(lookback)) - 1.0
    return _normalize(-np.sign(ret).fillna(0.0))


def carry(panel: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Long low-funding / short high-funding (z-score cross-sectionnel du funding)."""
    if "funding" not in panel.columns:
        raise ValueError("carry: le panel doit contenir une colonne 'funding'")
    wide = _pivot(panel, "funding")
    smooth = wide.rolling(int(window), min_periods=int(window)).mean()
    mu = smooth.mean(axis=1)
    sd = smooth.std(axis=1, ddof=0).replace(0.0, np.nan)
    z = smooth.sub(mu, axis=0).div(sd, axis=0)
    return _normalize((-z).fillna(0.0))
