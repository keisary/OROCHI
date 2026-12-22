"""Tests de causalité des features et absence de look-ahead."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.a4_filtre.src.features import FEATURES, feature_matrices, signal_frame
from approaches.a4_filtre.src.labels import barrier_sigma, labels_frame


def _synthetic_pivots(T=140, S=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=T, freq="D", tz="UTC")
    syms = [f"S{i}" for i in range(S - 1)] + ["BTCUSDT"]
    rets = pd.DataFrame(rng.normal(0.0, 0.03, size=(T, S)), index=idx, columns=syms)
    rets["BTCUSDT"] = rng.normal(0.0, 0.02, size=T)
    closes = pd.DataFrame(
        np.cumprod(np.vstack([np.ones(S), 1.0 + rets.to_numpy()[1:]]), axis=0) * 100.0,
        index=idx, columns=syms,
    )
    spread = rng.uniform(0.002, 0.02, size=(T, S))
    highs = closes * (1.0 + spread)
    lows = closes * (1.0 - spread)
    qv = pd.DataFrame(rng.uniform(1e5, 1e7, size=(T, S)), index=idx, columns=syms)
    tbq = qv * pd.DataFrame(rng.uniform(0.3, 0.7, size=(T, S)), index=idx, columns=syms)
    funding = pd.DataFrame(rng.normal(0.0, 0.0005, size=(T, S)), index=idx, columns=syms)
    elig = pd.DataFrame(True, index=idx, columns=syms)
    return idx, syms, closes, highs, lows, qv, tbq, funding, elig


def test_features_only_use_information_up_to_t():
    """Perturber toutes les barres > t0 ne change AUCUNE feature à t <= t0."""
    idx, syms, closes, highs, lows, qv, tbq, funding, elig = _synthetic_pivots()
    t0 = 100
    m1 = feature_matrices(closes, qv, tbq, funding)
    # perturbation massive du futur (barres > t0)
    c2 = closes.copy(); q2 = qv.copy(); tbq2 = tbq.copy(); f2 = funding.copy()
    c2.iloc[t0 + 1:] *= 3.0
    q2.iloc[t0 + 1:] *= 10.0
    tbq2.iloc[t0 + 1:] *= 0.1
    f2.iloc[t0 + 1:] += 0.05
    m2 = feature_matrices(c2, q2, tbq2, f2)
    for name, df in m1.items():
        a = df.iloc[: t0 + 1].to_numpy(dtype=float)
        b = m2[name].iloc[: t0 + 1].to_numpy(dtype=float)
        assert np.allclose(a, b, equal_nan=True), f"feature {name} fuit le futur"

    # la table longue n'utilise que des lignes <= t0 et les mêmes valeurs
    sf1 = signal_frame(closes, qv, tbq, funding, elig)
    sf2 = signal_frame(c2, q2, tbq2, f2, elig)
    f_feat = [c for c in FEATURES]
    a = sf1[sf1["ts"] <= idx[t0]][f_feat].to_numpy(dtype=float)
    b = sf2[sf2["ts"] <= idx[t0]][f_feat].to_numpy(dtype=float)
    assert len(a) > 0
    assert np.allclose(a, b, equal_nan=True)


def test_labels_do_not_depend_on_past_beyond_t_or_future_after_t_h():
    """Le label à t ne dépend que des barres t+1..t+H (et close[t] pour les seuils)."""
    idx, syms, closes, highs, lows, qv, tbq, funding, elig = _synthetic_pivots()
    side = pd.DataFrame(1.0, index=idx, columns=syms)
    sigma = barrier_sigma(closes.pct_change(), 20, 14)
    lab1 = labels_frame(closes, highs, lows, side, sigma, horizon=14, k=1.5)

    # (a) modifier les barres <= t ne doit pas changer le label à t (sauf close[t])
    h2 = highs.copy(); l2 = lows.copy()
    h2.iloc[:1] *= 100.0  # seule la barre 0 (avant t)
    l2.iloc[:1] *= 100.0
    lab2 = labels_frame(closes, h2, l2, side, sigma, horizon=14, k=1.5)
    assert np.allclose(lab1.iloc[1:40].to_numpy(), lab2.iloc[1:40].to_numpy(), equal_nan=True)

    # (b) modifier les barres > t+H ne doit pas changer le label à t
    t0 = 40
    h3 = highs.copy(); l3 = lows.copy()
    h3.iloc[t0 + 15:] *= 50.0
    l3.iloc[t0 + 15:] /= 50.0
    lab3 = labels_frame(closes, h3, l3, side, sigma, horizon=14, k=1.5)
    assert np.allclose(lab1.iloc[t0].to_numpy(), lab3.iloc[t0].to_numpy(), equal_nan=True)

    # (c) modifier une barre dans (t, t+H] peut changer le label -> le futur est bien utilisé
    h4 = highs.copy(); l4 = lows.copy()
    h4.iloc[t0 + 1] = 1e9
    l4.iloc[t0 + 1] = 1e-9
    lab4 = labels_frame(closes, h4, l4, side, sigma, horizon=14, k=1.5)
    assert np.allclose(lab4.iloc[t0].dropna().to_numpy(), 0.0)
