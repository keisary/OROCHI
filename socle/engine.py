"""Moteur de backtest panel OROCHI-FX.

Convention : les poids w_t sont fixés à la clôture de la barre t (information ≤ t) et
s'appliquent au rendement t → t+1 (close_{t+1}/close_t − 1). Les frais portent sur
|Δw_t| = |w_t − w_{t−1}| (le premier jour, |w_0|). Pas de funding en FX.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from socle.costs import CostModel, trade_cost


@dataclass
class BacktestResult:
    returns: pd.Series  # net
    gross: pd.Series
    fees: pd.Series
    turnover: pd.Series  # Σ_i |Δw_i|
    weights: pd.DataFrame


def forward_returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Rendement t → t+1 ; NaN si le close t+1 est absent (ou fin de série)."""
    return closes.pct_change(fill_method=None).shift(-1)


def run_backtest(
    weights: pd.DataFrame,
    closes: pd.DataFrame,
    spread_bps: pd.DataFrame | None = None,
    cost: CostModel | None = None,
) -> BacktestResult:
    cost = cost or CostModel()
    w = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    # pas de position sur un instrument sans barre à t
    w = w.where(closes.notna(), 0.0)

    fwd = forward_returns(closes)
    fwd = fwd.where(closes.notna(), 0.0).fillna(0.0)
    gross = (w * fwd).sum(axis=1)

    dw = w.diff()
    if len(dw) > 0:
        dw.iloc[0] = w.iloc[0]
    if spread_bps is None:
        sp = pd.DataFrame(0.0, index=w.index, columns=w.columns)
    else:
        sp = spread_bps.reindex(index=w.index, columns=w.columns).fillna(0.0)
    fees = trade_cost(dw, sp, cost)

    net = gross - fees
    turnover = dw.abs().sum(axis=1)
    return BacktestResult(net, gross, fees, turnover, w)
