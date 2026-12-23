"""Coûts DUKA : spread par instrument + slippage (pré-enregistrés).

Coût du jour t (décision à la clôture de t) :
    sum_i |w_{t,i} - w_{t-1,i}| * (0.5 * spread_bps_{t,i} + slippage_bps) / 10000
avec spread_bps = spread / close * 10000 (jour t, connu à la clôture).
Stress x2 : les deux composantes sont doublées.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_SLIPPAGE_BPS = 0.5
DEFAULT_SPREAD_FACTOR = 0.5


@dataclass
class SpreadCostModel:
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS
    spread_factor: float = DEFAULT_SPREAD_FACTOR
    fallback_spread_bps: float = 25.0

    def unit_cost_bps(self, spread_bps: pd.DataFrame) -> pd.DataFrame:
        sp = spread_bps.ffill().fillna(self.fallback_spread_bps)
        return self.spread_factor * sp + float(self.slippage_bps)

    def daily_cost(self, weights: pd.DataFrame, spread_bps: pd.DataFrame,
                   mult: float = 1.0) -> pd.Series:
        w = weights.fillna(0.0).astype(float)
        dW = w.diff()
        if len(dW):
            dW.iloc[0] = w.iloc[0]
        cost_bps = self.unit_cost_bps(spread_bps).reindex(index=w.index, columns=w.columns)
        cost_frac = (mult * cost_bps) / 1e4
        return (dW.abs() * cost_frac.fillna(0.0)).sum(axis=1)

    def scaled(self, mult: float) -> "SpreadCostModel":
        m = float(mult)
        if m < 0 or not np.isfinite(m):
            raise ValueError(f"mult invalid: {mult!r}")
        return SpreadCostModel(
            slippage_bps=self.slippage_bps * m,
            spread_factor=self.spread_factor * m,
            fallback_spread_bps=self.fallback_spread_bps,
        )
