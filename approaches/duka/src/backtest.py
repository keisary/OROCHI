"""Backtest DUKA : rendements t->t+1, coûts spread+slippage par instrument, métriques juge."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from socle.backtest.metrics import sharpe, summarize_metrics, turnover as turnover_metric

from .costs import SpreadCostModel
from .data import DataBundle, daily_returns
from .signals import PERIODS


@dataclass
class BacktestResult:
    returns: pd.Series
    gross: pd.Series
    fees: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame
    metrics: dict


def forward_returns(bundle: DataBundle) -> pd.DataFrame:
    """Rendement t -> t+1 : close_ff[t+1] / close_ff[t] - 1 (0 si NaN)."""
    r = bundle.close_ff.pct_change(fill_method=None).shift(-1)
    return r.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def run_backtest(weights: pd.DataFrame, bundle: DataBundle, n_trials: int = 1,
                 mult: float = 1.0, cost: SpreadCostModel | None = None) -> BacktestResult:
    cost = cost or SpreadCostModel()
    w = weights.reindex(index=bundle.dates, columns=bundle.symbols).fillna(0.0).astype(float)
    rets = forward_returns(bundle)
    gross = (w * rets).sum(axis=1)
    fees = cost.daily_cost(w, bundle.spread_ff, mult=mult)
    net = (gross - fees).fillna(0.0)

    dW = w.diff()
    if len(dW):
        dW.iloc[0] = w.iloc[0]
    turn = dW.abs().sum(axis=1)

    m = summarize_metrics(net, weights=w, n_trials=n_trials, periods=PERIODS)
    m["turnover"] = float(turnover_metric(w))
    m["sharpe_gross"] = float(sharpe(gross, periods=PERIODS))
    m["vol_ann"] = float(net.std(ddof=1) * np.sqrt(PERIODS))
    m["ann_return"] = float(net.mean() * PERIODS)
    m["ann_cost"] = float(fees.mean() * PERIODS)
    return BacktestResult(returns=net, gross=gross, fees=fees, turnover=turn, weights=w, metrics=m)


def metrics_on(net: pd.Series, weights: pd.DataFrame, mask, n_trials: int = 1,
               periods: int = PERIODS) -> dict:
    m = np.asarray(mask, dtype=bool)
    r = net[m]
    w = weights[m]
    out = summarize_metrics(r, weights=w, n_trials=n_trials, periods=periods)
    out["sharpe_gross"] = float(sharpe(r, periods=periods))
    out["vol_ann"] = float(r.std(ddof=1) * np.sqrt(periods)) if len(r) > 1 else 0.0
    out["ann_return"] = float(r.mean() * periods)
    return out
