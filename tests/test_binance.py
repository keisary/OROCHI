"""Tests BinanceAdapter : parsing hors-ligne + test reseau marque."""
from __future__ import annotations

import pandas as pd
import pytest

from socle.data.binance import parse_klines, parse_funding

RAW_KLINES = [[
    1609459200000, "100.0", "105.0", "95.0", "102.0", "1000.0", 1609545599999,
    "102000.0", 500, "800.0", "81600.0", "0",
]]

RAW_FUNDING = [{"symbol": "BTCUSDT", "fundingTime": 1609459200000,
                "fundingRate": "0.0001", "markPrice": "30000.0"}]


def test_parse_klines_columns():
    df = parse_klines(RAW_KLINES)
    assert len(df) == 1
    for col in ("ts", "open", "high", "low", "close", "volume", "quote_volume",
                "trades", "taker_buy_base", "taker_buy_quote"):
        assert col in df.columns
    assert df["ts"].iloc[0] == pd.Timestamp("2021-01-01", tz="UTC")
    assert df["close"].iloc[0] == 102.0
    assert df["taker_buy_base"].iloc[0] == 800.0
    assert df["trades"].iloc[0] == 500


def test_parse_funding():
    df = parse_funding(RAW_FUNDING)
    assert list(df.columns) == ["ts", "symbol", "funding_rate", "mark_price"]
    assert df["funding_rate"].iloc[0] == pytest.approx(0.0001)
    assert df["mark_price"].iloc[0] == pytest.approx(30000.0)
    assert df["ts"].iloc[0] == pd.Timestamp("2021-01-01", tz="UTC")


@pytest.mark.network
def test_network_list_perp_symbols():
    from socle.data.binance import BinanceAdapter
    syms = BinanceAdapter().list_perp_symbols()
    assert "BTCUSDT" in syms and len(syms) > 100
