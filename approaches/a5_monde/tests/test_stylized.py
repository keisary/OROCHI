"""Tests faits stylises + transformation PCA."""
from __future__ import annotations

import numpy as np

from approaches.a5_monde.src.generator import (PCAWindowTransform, stylized_stats_np,
                                               window_vols)


def test_stylized_stats_iid_normal():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 20, 10))
    s = stylized_stats_np(x)
    assert abs(s["mean"]) < 0.02
    assert abs(s["std"] - 1.0) < 0.05
    assert 2.6 < s["kurt"] < 3.5
    for lag in (1, 2, 3):
        assert abs(s[f"acf_abs_{lag}"]) < 0.08
    assert abs(s["xcorr"]) < 0.08


def test_stylized_stats_detects_correlation_and_vol_clustering():
    rng = np.random.default_rng(1)
    # actifs parfaitement correles
    base = rng.standard_normal((100, 20, 1))
    x = np.repeat(base, 8, axis=2)
    s = stylized_stats_np(x)
    assert s["xcorr"] > 0.95
    # clustering de volatilite : persistance de |r| (signe alterne -> acf > 0)
    n, l, a = 300, 20, 5
    vol = np.exp(0.8 * np.cumsum(rng.normal(0, 0.5, size=(n, l, 1)), axis=1))
    eps = rng.standard_normal((n, l, a))
    xv = vol * eps
    sv = stylized_stats_np(xv)
    assert sv["acf_abs_1"] > 0.03
    assert sv["kurt"] > 3.0


def test_pca_transform_roundtrip_and_variance():
    rng = np.random.default_rng(2)
    # donnees de faible rang + bruit
    u = rng.standard_normal((80, 5))
    w = rng.standard_normal((5, 40))
    x = (u @ w).reshape(80, 8, 5)
    pca = PCAWindowTransform(x, n_components=5)
    assert pca.transform(x).shape == (80, 1, 5)
    rec = pca.inverse(pca.transform(x))
    assert rec.shape == x.shape
    assert np.allclose(rec, x, atol=1e-6)
    assert pca.explained_var > 0.999


def test_window_vols_matches_std():
    x = np.random.default_rng(3).normal(0, 0.05, size=(10, 20, 4))
    v = window_vols(x)
    assert v.shape == (10,)
    assert np.allclose(v, x.reshape(10, -1).std(axis=1))
