"""Tests DukascopyStore (lit les donnees SKULD deja telechargees)."""
from __future__ import annotations

import pandas as pd
import pytest

from socle.data.dukascopy import DukascopyStore

pytestmark = pytest.mark.data

ROOT = "D:/SKULD/data/bars"


def test_codes():
    st = DukascopyStore(ROOT)
    codes = st.codes("1d")
    assert len(codes) == 93
    assert "EUR-USD" in codes


def test_bars_shape_and_range():
    st = DukascopyStore(ROOT)
    df = st.bars("EUR-USD", tf="1d", side="bid")
    for c in ("ts", "symbol", "open", "high", "low", "close", "volume"):
        assert c in df.columns
    assert df["ts"].min() <= pd.Timestamp("2003-05-04", tz="UTC")
    assert df["symbol"].iloc[0] == "EURUSD"
    assert df["ts"].is_monotonic_increasing


def test_bars_ask_differs_from_bid():
    st = DukascopyStore(ROOT)
    bid = st.bars("EUR-USD", tf="1d", side="bid")
    ask = st.bars("EUR-USD", tf="1d", side="ask")
    n = min(len(bid), len(ask))
    assert (ask["close"].iloc[:n].values >= bid["close"].iloc[:n].values - 1e-12).all()
