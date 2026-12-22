"""A8 — tests des features intraday (bornes, CVD, agregation, absence de fuite)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from _helpers import make_bars
from src.features import (BARS_PER_DAY, FEATURE_COLS, daily_features, normalize_bars)


def test_taker_ratio_bounded(bars):
    df = daily_features(bars)
    assert len(df) == 5
    assert df["tbr_1d"].between(0.0, 1.0).all()
    for c in ("imb_1b", "imb_4b", "imb_12b", "imb_4h", "imb_1d", "imb_3d"):
        col = df[c].dropna()
        assert len(col) > 0
        assert col.between(-1.0, 1.0).all(), c
    # coherence : tbr = (1 + imb_1d) / 2
    assert np.allclose(df["tbr_1d"], (1.0 + df["imb_1d"]) / 2.0)


def test_daily_aggregation(bars):
    df = daily_features(bars)
    b = normalize_bars(bars)
    day = b.index.floor("D")
    d0 = day.unique()[0]
    g0 = b[day == d0]
    a0 = df.loc[df.index[0]]
    close0 = g0["close"].iloc[-1]
    assert np.isclose(a0["range_1d"], (g0["high"].max() - g0["low"].min()) / close0)
    assert np.isclose(a0["tbr_1d"], g0["taker_buy_base"].sum() / g0["volume"].sum())
    close1 = b[day == day.unique()[1]]["close"].iloc[-1]
    assert np.isclose(df["ret_1d"].iloc[1], close1 / close0 - 1.0)
    assert np.isclose(df["mom_1d"].iloc[1], df["ret_1d"].iloc[1])
    # une ligne par jour UTC, index = minuit UTC
    assert (df.index == pd.DatetimeIndex(day.unique())).all()
    assert str(df.index.tz) == "UTC"
    assert len(normalize_bars(bars)) == 5 * BARS_PER_DAY


def test_cvd_and_imbalance_cumulative(bars):
    """CVD = cumul (taker buy - taker sell) ; un jour 100% acheteur a un CVD positif."""
    b = bars.copy()
    # 30 jours de flux vendeur puis un dernier jour 100% acheteur
    base = make_bars(35, seed=3)
    ts = pd.to_datetime(base["ts"], utc=True)
    day = ts.dt.floor("D")
    last_day = day.max()
    base["taker_buy_base"] = base["volume"] * np.where(day == last_day, 1.0, 0.0)
    df = daily_features(base)
    last = df.iloc[-1]
    imb = last["imb_1d"]
    assert np.isclose(imb, 1.0)  # tout acheteur
    assert df["cvd_z"].iloc[-1] > 5.0  # ecart massif vs historique vendeur
    prev = df.iloc[-2]
    assert prev["imb_1d"] == -1.0
    assert df["cvd_z"].iloc[-2] < -1.0
    # imb_3d = somme delta 3j / somme volume 3j
    b3 = base[day >= (last_day - pd.Timedelta(days=2))]
    d3 = (2.0 * b3["taker_buy_base"].sum() - b3["volume"].sum()) / b3["volume"].sum()
    assert np.isclose(last["imb_3d"], d3)


def test_no_lookahead_features(bars):
    """Modifier les barres apres le jour 2 ne change aucune feature <= jour 2."""
    df_ref = daily_features(bars)
    cut_day = pd.Timestamp("2024-01-03", tz="UTC")  # jour 2 (0-indexe)
    mod = bars.copy()
    ts = pd.to_datetime(mod["ts"], utc=True)
    fut = ts >= cut_day + pd.Timedelta(days=1)
    mod.loc[fut, "close"] *= 1.7
    mod.loc[fut, "high"] *= 1.7
    mod.loc[fut, "low"] *= 1.7
    mod.loc[fut, "open"] *= 1.7
    mod.loc[fut, "volume"] *= 3.0
    mod.loc[fut, "quote_volume"] *= 3.0
    mod.loc[fut, "trades"] *= 3
    mod.loc[fut, "taker_buy_base"] = mod.loc[fut, "volume"] * 0.99
    df_mod = daily_features(mod)
    keep = df_ref.index <= cut_day
    pd.testing.assert_frame_equal(df_ref.loc[keep], df_mod.loc[keep])
    # et le jour suivant, lui, a change
    assert not df_ref.loc[df_ref.index > cut_day].equals(df_mod.loc[df_mod.index > cut_day])


def test_normalize_bars_fills_gaps():
    b = make_bars(1, seed=1)
    drop_idx = [10, 11, 12]
    trimmed = b.drop(index=drop_idx).reset_index(drop=True)
    nb = normalize_bars(trimmed)
    assert len(nb) == len(b)
    assert nb["volume"].iloc[drop_idx].sum() == 0.0
    assert np.isfinite(nb["close"]).all()
    df = daily_features(trimmed)
    assert len(df) == 1
    assert np.isfinite(df["tbr_1d"].iloc[0])
    assert set(FEATURE_COLS).issubset(df.columns)
