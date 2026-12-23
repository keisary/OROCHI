"""Modele de couts OROCHI : cout proportionnel au turnover (en bps)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class CostModel:
    taker_bps: float = 5.0
    slippage_bps: float = 1.0

    def trade_cost(self, turnover: pd.Series) -> pd.Series:
        """Cout par periode = turnover * (taker + slippage) / 10 000."""
        return turnover * (float(self.taker_bps) + float(self.slippage_bps)) / 10_000.0

    def scaled(self, multiplier: float) -> "CostModel":
        m = float(multiplier)
        if m < 0 or m != m:
            raise ValueError(f"multiplier must be >= 0, got {multiplier!r}")
        return CostModel(taker_bps=self.taker_bps * m, slippage_bps=self.slippage_bps * m)
