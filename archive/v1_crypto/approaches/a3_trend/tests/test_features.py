"""Tests features causales A3."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a3_trend.src.features import (
    FEATURE_NAMES, MIN_VALID_IN_SEQ, SEQ_LEN, build_features, build_sequences,
)


def synthetic_panel(n_dates: int = 140, n_symbols: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D", tz="UTC")
    rows = []
    prices = {f"S{i}": 100.0 for i in range(n_symbols)}
    for d in dates:
        for j, sym in enumerate(prices):
            r = float(rng.normal(0.0, 0.02 + 0.004 * j))
            prices[sym] *= (1.0 + r)
            vol = float(1e6 * (1.0 + 0.2 * rng.normal()))
            vol = max(vol, 1.0)
            rows.append({
                "ts": d, "symbol": sym, "open": prices[sym] * 0.99,
                "high": prices[sym] * 1.02, "low": prices[sym] * 0.98,
                "close": prices[sym], "volume": vol,
                "quote_volume": vol * prices[sym], "trades": 1000,
                "taker_buy_base": vol * float(np.clip(0.5 + 0.05 * rng.normal(), 0.05, 0.95)),
                "funding": float(rng.normal(0.0001, 0.0002)),
            })
    return pd.DataFrame(rows)


def test_build_features_shapes_and_finiteness():
    panel = synthetic_panel()
    f = build_features(panel)
    assert f.X.shape == (140, 8, len(FEATURE_NAMES))
    assert f.X.shape[-1] == 5
    assert np.isfinite(f.X).all()
    assert f.elig.shape == (140, 8) and f.elig.dtype == bool
    assert f.ready.dtype == bool
    # pas de sequence exploitable avant SEQ_LEN-1 jours
    assert not f.ready[:SEQ_LEN - 1].any()
    assert f.ready[SEQ_LEN - 1:].all()  # panel synthetique complet
    assert MIN_VALID_IN_SEQ <= SEQ_LEN
    seq = build_sequences(f.X, f.elig, f.ready, 60, 70)
    assert seq["x"].shape[1:] == (SEQ_LEN, len(FEATURE_NAMES))
    assert seq["x"].shape[0] == seq["t_idx"].shape[0] == seq["s_idx"].shape[0]


def test_features_do_not_depend_on_future():
    panel1 = synthetic_panel(seed=1)
    panel2 = panel1.copy()
    cutoff = pd.Timestamp("2024-03-01", tz="UTC")  # ~jour 60
    future = pd.to_datetime(panel2["ts"], utc=True) > cutoff
    # on bouleverse tout le futur (prix x3, volumes x10, funding inverse)
    panel2.loc[future, "close"] = panel2.loc[future, "close"] * 3.0
    panel2.loc[future, "volume"] = panel2.loc[future, "volume"] * 10.0
    panel2.loc[future, "quote_volume"] = panel2.loc[future, "quote_volume"] * 30.0
    panel2.loc[future, "taker_buy_base"] = panel2.loc[future, "taker_buy_base"] * 5.0
    panel2.loc[future, "funding"] = -panel2.loc[future, "funding"]

    f1 = build_features(panel1)
    f2 = build_features(panel2)
    idx = int(np.flatnonzero(f1.dates <= cutoff)[-1])
    np.testing.assert_allclose(f1.X[:idx + 1], f2.X[:idx + 1], atol=1e-6)
    # les features d'apres changent bien
    assert not np.allclose(f1.X[idx + 1:], f2.X[idx + 1:])
    # le label fwd a la date cutoff utilise close[cutoff+1] : il change (c'est le futur)
    assert not np.allclose(f1.fwd[idx], f2.fwd[idx])
