"""Tests du schema du panel OROCHI."""
from __future__ import annotations

import pandas as pd
import pytest

from socle.data.schema import PANEL_COLS, REQUIRED, validate_panel


def _mini():
    return pd.DataFrame({
        "ts": ["2024-01-02", "2024-01-01"],
        "symbol": ["ETHUSDT", "BTCUSDT"],
        "close": [2500.0, 42000.0],
    })


def test_validate_panel_sorts_and_utc():
    out = validate_panel(_mini())
    assert str(out["ts"].dtype).startswith("datetime64") and str(out["ts"].dtype).endswith("UTC]")
    assert out["ts"].is_monotonic_increasing
    assert list(out["symbol"]) == ["BTCUSDT", "ETHUSDT"]


def test_validate_panel_raises_on_missing():
    df = _mini().drop(columns=["close"])
    with pytest.raises(ValueError):
        validate_panel(df)


def test_schema_cols_defined():
    assert "ts" in REQUIRED and "symbol" in REQUIRED and "close" in REQUIRED
    for c in ("ts", "symbol", "open", "high", "low", "close", "volume", "funding"):
        assert c in PANEL_COLS
