"""Tests du signal et des poids A2 : signe, normalisation, seuil, quantiles, residu."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.a2_porteur.src.signals import (
    residualize_cs, strategy_weights, weights_from_z,
)
from approaches.a2_porteur.tests.helpers import make_frames


def test_weight_sign_low_funding_long():
    """Funding bas -> poids long (positif) ; funding haut -> poids short (negatif)."""
    idx, syms, closes, funding, elig = make_frames(n=16)
    w = strategy_weights(funding, closes, elig, window=3, lag=1)
    row = w.iloc[3]  # premier jour avec 3 jours de funding (lag 1)
    assert abs(row.abs().sum() - 1.0) < 1e-9
    assert row[syms[0]] < 0.0   # S0 = funding le plus haut -> short
    assert row[syms[-1]] > 0.0  # S(k-1) = funding le plus bas -> long
    assert abs(row.sum()) < 1e-9


@pytest.mark.parametrize("kwargs", [
    dict(scheme="z"),
    dict(scheme="z", threshold=1.0),
    dict(scheme="z_vol"),
    dict(scheme="quantile"),
    dict(scheme="z", residualize=True),
    dict(scheme="z", exclude_abs=0.003),
])
def test_weights_normalized_dollar_neutral(kwargs):
    """|w| <= 1 par nom, somme |w| = 1, somme w = 0, poids nuls hors univers."""
    idx, syms, closes, funding, elig = make_frames(n=45, k=8)
    elig.iloc[-5:, 0] = False  # S0 sort de l'univers eligible les 5 derniers jours
    w = strategy_weights(funding, closes, elig, window=3, lag=1, **kwargs)
    active = w.abs().sum(axis=1) > 0
    assert active.any()
    assert np.allclose(w[active].abs().sum(axis=1), 1.0, atol=1e-9)
    assert np.allclose(w[active].sum(axis=1), 0.0, atol=1e-9)
    assert (w.abs().to_numpy() <= 0.5 + 1e-9).all()
    assert np.isfinite(w.to_numpy()).all()
    assert (w.iloc[-5:][syms[0]].abs() < 1e-12).all()


def test_threshold_zeroes_small_z():
    """Variante seuil : |z| <= 1 -> poids 0 ; le reste est dollar-neutre et gross 1."""
    idx = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    z = pd.DataFrame([[3.0, 0.5, -0.2, -2.0, 1.5]], index=idx, columns=list("ABCDE"))
    w = weights_from_z(z, scheme="z", threshold=1.0).iloc[0]
    assert w["B"] == 0.0 and w["C"] == 0.0
    assert w["A"] < 0.0 and w["D"] > 0.0 and w["E"] < 0.0  # z=-2 -> long ; z=+1.5 -> short
    assert abs(w.sum()) < 1e-12
    assert abs(w.abs().sum() - 1.0) < 1e-12


def test_quantile_weights_equal_weighted_legs():
    """Quintile/quantile : 0.5/k par nom dans chaque jambe, disjointes."""
    idx = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    z = pd.DataFrame([[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 0.5]],
                     index=idx, columns=list("ABCDEFGH"))
    row = weights_from_z(z, scheme="quantile", quantile=0.25).iloc[0]
    # n=8, k=2 : longs A(-3), B(-2) ; shorts F(2), G(3)
    assert row["A"] == pytest.approx(0.25) and row["B"] == pytest.approx(0.25)
    assert row["F"] == pytest.approx(-0.25) and row["G"] == pytest.approx(-0.25)
    assert (row[["C", "D", "E", "H"]] == 0.0).all()
    assert abs(row.sum()) < 1e-12 and abs(row.abs().sum() - 1.0) < 1e-12


def test_residualization_orthogonal_to_factor():
    """Le residu cross-sectionnel est orthogonal a l'intercept et au facteur."""
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    syms = list("ABCDEF")
    x = pd.DataFrame(rng.normal(size=(10, 6)), index=idx, columns=syms)
    y = pd.DataFrame(2.0 * x.to_numpy() + rng.normal(scale=0.1, size=(10, 6)),
                     index=idx, columns=syms)
    res = residualize_cs(y, x)
    for dt in idx:
        r = res.loc[dt].to_numpy()
        xx = x.loc[dt].to_numpy()
        assert abs(r.mean()) < 1e-9
        assert abs((r * xx).mean()) < 1e-9


def test_extreme_funding_excluded():
    """Un nom au funding > 0.3 %/j est exclu du book (poids 0) dans la variante exclusion."""
    idx, syms, closes, funding, elig = make_frames(n=20, k=6)
    funding[syms[0]] = 0.01  # 1 %/j > 0.3 %/j tous les jours
    w = strategy_weights(funding, closes, elig, window=3, lag=1, exclude_abs=0.003)
    assert (w[syms[0]].abs() < 1e-12).all()
    w_no = strategy_weights(funding, closes, elig, window=3, lag=1)
    assert w_no[syms[0]].abs().sum() > 0.0
