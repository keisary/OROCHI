"""Tests des controles (random, shuffle) et des baselines (tsmom, reversal, carry, equal_weight)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from socle.backtest.controls import random_weights, shuffle_returns
from socle.baselines.rules import carry, equal_weight, nochange, reversal, tsmom


def _panel():
    dates = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    rows = []
    a = [100.0, 110.0, 99.0, 121.0]
    for i, d in enumerate(dates):
        rows.append({"ts": d, "symbol": "A", "close": a[i], "funding": 0.001})
        rows.append({"ts": d, "symbol": "B", "close": 100.0, "funding": -0.001})
        rows.append({"ts": d, "symbol": "C", "close": 50.0, "funding": 0.0})
    return pd.DataFrame(rows)


def test_equal_weight_sums_to_one():
    w = equal_weight(_panel())
    assert w.iloc[0].sum() == pytest.approx(1.0)
    assert (w.iloc[0] > 0).all()


def test_nochange_is_zero():
    w = nochange(_panel())
    assert (w.values == 0).all()


def test_tsmom_sign():
    w = tsmom(_panel(), lookback=1)
    assert w.iloc[1]["A"] > 0
    assert abs(w.iloc[1]["B"]) < 1e-12


def test_reversal_sign():
    w = reversal(_panel(), lookback=1)
    assert w.iloc[1]["A"] < 0


def test_carry_sign():
    w = carry(_panel(), window=2)
    # funding A > 0 -> short ; funding B < 0 -> long
    assert w.iloc[2]["A"] < 0
    assert w.iloc[2]["B"] > 0
    assert abs(w.iloc[2].abs().sum() - 1.0) < 1e-9


def test_random_weights_deterministic_and_neutral():
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    w1 = random_weights(idx, ["A", "B", "C", "D"], n_long=1, n_short=1, seed=42)
    w2 = random_weights(idx, ["A", "B", "C", "D"], n_long=1, n_short=1, seed=42)
    assert w1.equals(w2)
    assert (w1.sum(axis=1).abs() < 1e-12).all()
    assert ((w1 > 0).sum(axis=1) == 1).all() and ((w1 < 0).sum(axis=1) == 1).all()


def test_shuffle_returns_keeps_values():
    r = pd.Series([0.01, -0.02, 0.03, 0.0])
    s = shuffle_returns(r, seed=7)
    assert sorted(s.round(10)) == sorted(r.round(10))
    assert not s.equals(r)
