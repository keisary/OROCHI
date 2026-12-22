"""Moteur de backtest panel (cross-sectionnel, vectoriel).

Convention anti look-ahead : les poids ``w_t`` sont fixes a la cloture de t
(decision avec l'information <= t) et s'appliquent au rendement t -> t+1
(``close[t+1]/close[t] - 1``). Cout facture sur le turnover |w_t - w_{t-1}|,
funding journalier (positif = paye par les longs) facture a w_t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import CostModel
from .metrics import summarize_metrics


def run_panel_backtest(weights: pd.DataFrame, closes: pd.DataFrame,
                       cost: CostModel, funding_daily: pd.DataFrame | None = None,
                       n_trials: int = 1, periods: int = 365) -> dict:
    closes = closes.sort_index()
    w = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    gross = (w * rets).sum(axis=1)

    dW = w.diff()
    if len(dW):
        dW.iloc[0] = w.iloc[0]
    turn = dW.abs().sum(axis=1)
    fees = cost.trade_cost(turn)

    if funding_daily is not None:
        f = funding_daily.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
        funding_cost = (w * f).sum(axis=1)
    else:
        funding_cost = pd.Series(0.0, index=closes.index)

    net = (gross - fees - funding_cost).fillna(0.0)
    equity = (1.0 + net).cumprod()
    metrics = summarize_metrics(net, weights=w, n_trials=n_trials, periods=periods)
    return {"returns": net, "equity": equity, "turnover": turn, "metrics": metrics}
