"""Modèle de coût OROCHI-FX : par barre, Σ_i |Δw_i| × (½·spread_bps_i + slippage_bps) × 1e-4."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CostModel:
    """Coûts proportionnels au turnover, spread par instrument (bps) + slippage fixe (bps).

    `mult` permet le stress (×2 par exemple) : spread ET slippage sont multipliés.
    """

    slippage_bps: float = 0.5
    mult: float = 1.0

    def stressed(self, mult: float) -> CostModel:
        return CostModel(slippage_bps=self.slippage_bps, mult=self.mult * mult)


def trade_cost(dw: pd.DataFrame, spread_bps: pd.DataFrame, cost: CostModel) -> pd.Series:
    """Coût (en rendement, ex. 1e-4 = 1 bp) par date : Σ_i |Δw_i| × (½ spread + slippage) / 1e4."""
    sp = spread_bps.reindex(index=dw.index, columns=dw.columns).fillna(0.0).astype(float)
    per_asset = dw.abs() * cost.mult * (0.5 * sp + cost.slippage_bps)
    return per_asset.sum(axis=1) * 1e-4
