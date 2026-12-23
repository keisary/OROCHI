"""Tests de PanelStore (lecture/ecriture parquet, filtres)."""
from __future__ import annotations

import pandas as pd
import pytest

from socle.data.store import PanelStore


def _df():
    return pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"]),
        "symbol": ["BTCUSDT", "BTCUSDT", "ETHUSDT"],
        "open": [100.0, 101.0, 10.0],
        "high": [101.0, 102.0, 11.0],
        "low": [99.0, 100.0, 9.0],
        "close": [101.0, 102.0, 11.0],
        "volume": [1.0, 2.0, 3.0],
    })


def test_store_roundtrip(tmp_path):
    st = PanelStore(tmp_path)
    st.write_panel("t", _df())
    out = st.read_panel("t")
    assert len(out) == 3
    assert list(out.columns) == list(_df().columns)


def test_store_filters(tmp_path):
    st = PanelStore(tmp_path)
    st.write_panel("t", _df())
    assert len(st.read_panel("t", symbols=["BTCUSDT"])) == 2
    assert len(st.read_panel("t", start="2024-01-02")) == 1
    assert len(st.read_panel("t", end="2024-01-01")) == 2


def test_list_panels(tmp_path):
    st = PanelStore(tmp_path)
    st.write_panel("t", _df())
    st.write_panel("u", _df())
    assert st.list_panels() == ["t", "u"]


def test_missing_panel_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PanelStore(tmp_path).read_panel("nope")
