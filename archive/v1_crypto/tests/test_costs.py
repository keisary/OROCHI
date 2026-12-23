"""Tests du modele de couts OROCHI."""
from __future__ import annotations

import pandas as pd
import pytest

from socle.backtest.costs import CostModel


def test_trade_cost_bps():
    cm = CostModel(taker_bps=5.0, slippage_bps=1.0)
    out = cm.trade_cost(pd.Series([2.0]))
    assert out.iloc[0] == pytest.approx(2.0 * 6.0 / 10_000.0)


def test_zero_turnover_zero_cost():
    cm = CostModel()
    assert cm.trade_cost(pd.Series([0.0])).iloc[0] == 0.0


def test_scaled_multiplier():
    cm = CostModel(taker_bps=5.0, slippage_bps=1.0)
    c2 = cm.scaled(2.0)
    assert c2.taker_bps == pytest.approx(10.0)
    s1 = cm.trade_cost(pd.Series([1.0])).iloc[0]
    s2 = c2.trade_cost(pd.Series([1.0])).iloc[0]
    assert s2 == pytest.approx(2.0 * s1)


def test_negative_multiplier_raises():
    with pytest.raises(ValueError):
        CostModel().scaled(-1.0)
