"""Tests du moteur de backtest panel OROCHI."""
from __future__ import annotations

import pandas as pd
import pytest

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest


def _frames():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"], utc=True)
    closes = pd.DataFrame({"A": [100.0, 110.0, 110.0], "B": [100.0, 100.0, 110.0]}, index=idx)
    weights = pd.DataFrame({"A": [1.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=idx)
    return idx, closes, weights


def test_basic_returns_and_costs():
    idx, closes, w = _frames()
    cm = CostModel(taker_bps=5.0, slippage_bps=1.0)
    res = run_panel_backtest(w, closes, cm)
    # jour 1 : +10 % sur A, cout 6 bps (entree), rien d'autre
    assert res["returns"].iloc[0] == pytest.approx(0.10 - 0.0006)
    # jour 2 : position fermee -> -6 bps
    assert res["returns"].iloc[1] == pytest.approx(-0.0006)
    # jour 3 : plus de position -> 0
    assert res["returns"].iloc[2] == pytest.approx(0.0)


def test_turnover_series():
    idx, closes, w = _frames()
    res = run_panel_backtest(w, closes, CostModel())
    assert res["turnover"].iloc[0] == pytest.approx(1.0)
    assert res["turnover"].iloc[1] == pytest.approx(1.0)
    assert res["turnover"].iloc[2] == pytest.approx(0.0)


def test_funding_charged_to_long():
    idx, closes, w = _frames()
    funding = pd.DataFrame({"A": [0.001, 0.0, 0.0], "B": [0.0, 0.0, 0.0]}, index=idx)
    res = run_panel_backtest(w, closes, CostModel(), funding_daily=funding)
    assert res["returns"].iloc[0] == pytest.approx(0.10 - 0.0006 - 0.001)


def test_equity_compounds():
    idx, closes, w = _frames()
    res = run_panel_backtest(w, closes, CostModel())
    r = res["returns"]
    assert res["equity"].iloc[0] == pytest.approx(1.0 + r.iloc[0])
    assert res["equity"].iloc[2] == pytest.approx((1 + r).prod())


def test_metrics_present():
    idx, closes, w = _frames()
    res = run_panel_backtest(w, closes, CostModel())
    for k in ("sharpe", "t_stat", "max_drawdown", "dsr", "turnover", "n_periods"):
        assert k in res["metrics"]
