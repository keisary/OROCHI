"""Tests des panneaux FX (phase M1 — portes G1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / "data" / "panels"
DEV_END = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
END = pd.Timestamp("2026-12-18 23:59:59", tz="UTC")
START = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")
COLS = ["ts", "symbol", "open", "high", "low", "close", "volume", "bid_close", "ask_close", "spread", "spread_bps"]
METALS = {"XAUUSD", "XAGUSD"}
ALL_SYMBOLS = {
    "EURUSD",
    "USDJPY",
    "GBPUSD",
    "EURJPY",
    "USDCHF",
    "EURCHF",
    "USDCAD",
    "GBPJPY",
    "AUDUSD",
    "EURGBP",
    "EURAUD",
    "AUDJPY",
    "EURCAD",
    "NZDUSD",
    "CHFJPY",
    "CADJPY",
    "USDSGD",
    "GBPCHF",
    "GBPAUD",
    "GBPCAD",
    "AUDCAD",
    "AUDNZD",
    "EURNZD",
    "XAUUSD",
    "XAGUSD",
}


@pytest.fixture(scope="module")
def panels():
    out = {}
    for tf in ("1h", "4h"):
        p = PANELS / f"fx_{tf}.parquet"
        assert p.exists(), f"panneau manquant: {p}"
        out[tf] = pd.read_parquet(p)
    return out


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_columns_and_symbols(panels, tf):
    df = panels[tf]
    assert list(df.columns) == COLS
    assert set(df["symbol"].unique()) == ALL_SYMBOLS
    assert df["symbol"].nunique() == 25


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_ts_bounds_and_no_dupes(panels, tf):
    df = panels[tf]
    ts = pd.to_datetime(df["ts"], utc=True)
    assert ts.min() >= START
    assert ts.max() <= END
    assert not df.duplicated(["ts", "symbol"]).any()
    # tri (ts, symbol)
    assert df.equals(df.sort_values(["ts", "symbol"]).reset_index(drop=True))


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_mid_and_spread_consistency(panels, tf):
    df = panels[tf]
    assert np.allclose(df["close"], (df["bid_close"] + df["ask_close"]) / 2, rtol=0, atol=1e-9)
    assert np.allclose(df["spread"], df["ask_close"] - df["bid_close"], atol=1e-12)
    assert np.allclose(df["spread_bps"], df["spread"] / df["close"] * 1e4, rtol=1e-6)
    assert (df["spread"] > 0).all()
    assert not df[["open", "high", "low", "close"]].isna().any().any()


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_ohlc_sanity(panels, tf):
    df = panels[tf]
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["high"] >= df["low"]).all()
    assert (df[["open", "high", "low", "close"]] > 0).all().all()


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_dev_and_holdout_populated(panels, tf):
    df = panels[tf]
    ts = pd.to_datetime(df["ts"], utc=True)
    assert (ts <= DEV_END).sum() > 250_000
    assert (ts > DEV_END).sum() > 150_000


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_coverage_versus_grid(panels, tf):
    """Couverture DEV ≥ 99 % (paires) / ≥ 94 % (métaux, pause quotidienne)."""
    df = panels[tf]
    dev = df[pd.to_datetime(df["ts"], utc=True) <= DEV_END]
    grid = pd.DatetimeIndex(sorted(dev["ts"].unique()))
    for sym, g in dev.groupby("symbol"):
        exp = len(grid[(grid >= g["ts"].min()) & (grid <= g["ts"].max())])
        cov = len(g) / exp
        thr = 0.94 if sym in METALS else 0.99
        assert cov >= thr, f"{tf} {sym}: couverture DEV {cov:.4f} < {thr}"
