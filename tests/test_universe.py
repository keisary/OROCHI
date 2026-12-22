"""Tests de l'univers point-in-time deduit du panel."""
from __future__ import annotations

import pandas as pd

from socle.data.universe import Universe


def _panel():
    return pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-03"]),
        "symbol": ["BTCUSDT", "BTCUSDT", "ETHUSDT", "ETHUSDT"],
        "close": [1.0, 1.0, 1.0, 1.0],
    })


def test_universe_members():
    u = Universe.from_panel(_panel())
    assert u.members("2024-01-01") == ["BTCUSDT", "ETHUSDT"]
    assert u.members("2024-01-02") == ["BTCUSDT", "ETHUSDT"]
    assert u.members("2024-01-03") == ["ETHUSDT"]
    assert u.members("2024-02-01") == []


def test_universe_symbols_sorted():
    u = Universe.from_panel(_panel())
    assert u.symbols == ["BTCUSDT", "ETHUSDT"]
