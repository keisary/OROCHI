"""DUKA1H — risk overlay causal : vol targeting EWMA (pré-enregistré pour E10)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PERIODS_PER_YEAR
from .data import WidePanel


def grid_dates(wide: WidePanel) -> pd.DatetimeIndex:
    """Date UTC (minuit UTC) de chaque barre de la grille horaire."""
    return pd.DatetimeIndex(wide.ts.tz_convert("UTC").date).tz_localize("UTC")


def vol_target_scale(daily_gross: pd.Series, target: float = 0.10, lam: float = 0.94,
                     cap: float = 2.0, floor: float = 0.04) -> pd.Series:
    """k_t = clip(target / vol_ann_{t-1}, 0, cap), vol EWMA des rendements bruts passés.

    Le décalage (shift(1)) garantit que l'échelle du jour t n'utilise que les
    rendements jusqu'à t-1.
    """
    g = daily_gross.fillna(0.0).astype(float)
    var = (g ** 2).ewm(alpha=1.0 - lam, adjust=False).mean()
    vol = np.sqrt(var * PERIODS_PER_YEAR).clip(lower=floor)
    k = (float(target) / vol).clip(upper=float(cap))
    return k.shift(1).fillna(1.0)


def apply_daily_scale(wide: WidePanel, weights: pd.DataFrame, scale: pd.Series) -> pd.DataFrame:
    dates = grid_dates(wide)
    k = scale.reindex(dates).ffill().fillna(1.0).to_numpy()
    return weights.mul(k, axis=0)
