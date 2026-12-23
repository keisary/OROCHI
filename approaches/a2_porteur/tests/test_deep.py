"""Tests v2 deep : lag 0, age, squeeze, invvol, bande de no-trade, cap, vol targeting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.a2_porteur.src.pipeline import billed_funding, build_weights
from approaches.a2_porteur.src.signals import (
    apply_vol_target, build_signal, listing_age, net_returns, quantile_weights,
    strategy_weights, strategy_weights_v2,
)
from approaches.a2_porteur.tests.helpers import make_frames


def test_v2_defaults_match_v0():
    """Avec les defauts, strategy_weights_v2 reproduit exactement la v0."""
    idx, syms, closes, funding, elig = make_frames(n=60, k=10)
    for kw in (dict(scheme="quantile", quantile=0.2, rebal=1),
               dict(scheme="quantile", quantile=0.2, rebal=5),
               dict(scheme="z", rebal=1),
               dict(scheme="z_vol", rebal=1),
               dict(scheme="z", residualize=True, threshold=1.0),
               dict(scheme="quantile", quantile=0.2, threshold=1.0, exclude_abs=0.003)):
        w0 = strategy_weights(funding, closes, elig, window=7, lag=1, **kw)
        w1 = strategy_weights_v2(funding, closes, elig, window=7, lag=1, **kw)
        pd.testing.assert_frame_equal(w0, w1)


def test_listing_age_and_min_age_filter():
    """min_age exclut un nom tant que son historique est < min_age jours de bourse."""
    idx, syms, closes, funding, elig = make_frames(n=30, k=6)
    closes2 = closes.copy()
    closes2.iloc[:12, 0] = np.nan  # S0 n'a un close qu'a partir de la ligne 12
    age = listing_age(closes2)
    assert age.iloc[11, 0] == 0 and age.iloc[12, 0] == 1 and age.iloc[29, 0] == 18
    z = build_signal(funding, closes2, elig, window=3, lag=1, min_age=10)
    assert np.isnan(z.iloc[20, 0])       # age 9 -> exclu
    assert np.isfinite(z.iloc[21, 0])    # age 10 -> inclus
    assert np.isfinite(z.iloc[20, 1])    # les autres noms ne sont pas touches


def test_lag0_is_causal_and_uses_funding_t():
    """lag 0 : le poids de t utilise le funding de t (connu a la cloture), jamais t+1."""
    idx, syms, closes, funding, elig = make_frames(n=20, k=6)
    z0 = build_signal(funding, closes, elig, window=3, lag=0)
    t = 8
    f_choc = funding.copy()
    f_choc.loc[idx[t], syms[0]] += 0.01
    z1 = build_signal(f_choc, closes, elig, window=3, lag=0)
    pd.testing.assert_frame_equal(z0.loc[idx[:t - 1]], z1.loc[idx[:t - 1]])
    assert not np.allclose(z0.loc[idx[t]].to_numpy(), z1.loc[idx[t]].to_numpy())
    f_fut = funding.copy()
    f_fut.iloc[t + 1:] += 0.01
    z2 = build_signal(f_fut, closes, elig, window=3, lag=0)
    pd.testing.assert_frame_equal(z0.loc[idx[:t]], z2.loc[idx[:t]])


def test_squeeze_filter_excludes_extreme_runup():
    """Un nom dont le rendement 7 j depasse squeeze_cap est exclu du signal."""
    idx, syms, closes, funding, elig = make_frames(n=30, k=6)
    c2 = closes.copy()
    c2.loc[idx[20]:, syms[0]] *= 2.0  # +100 % sur 7 jours a t=20
    z = build_signal(funding, c2, elig, window=3, lag=1, squeeze_cap=0.5, squeeze_lookback=7)
    assert np.isnan(z.loc[idx[20], syms[0]])
    assert np.isfinite(z.loc[idx[20], syms[1]])
    assert np.isfinite(z.loc[idx[19], syms[0]])  # avant le run-up, le nom reste actif


def test_quantile_weights_dollar_neutral_and_signs():
    """Poids long low-z / short high-z, somme 0, gross 1, symetrie des jambes."""
    idx = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    z = pd.DataFrame([[-5.0, -4, -3, -2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5]],
                     index=idx, columns=list("ABCDEFGHIJKLMNOP"))
    row = quantile_weights(z, quantile=0.2).iloc[0]  # n=16, q=0.2 -> k=3
    assert (row > 0).sum() == 3 and (row < 0).sum() == 3
    assert row["A"] == pytest.approx(0.5 / 3) and row["P"] == pytest.approx(-0.5 / 3)
    assert abs(row.sum()) < 1e-12 and abs(row.abs().sum() - 1.0) < 1e-12
    assert (row[["A", "B", "C"]] > 0).all() and (row[["N", "O", "P"]] < 0).all()


def test_invvol_weights_lower_vol_higher_weight():
    """invvol : dans chaque jambe, un nom moins volatil recoit un poids plus grand."""
    idx = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    z = pd.DataFrame([[-4.0, -3, -2, -1, 0, 1, 2, 3, 4, 0.5, -0.5, 1.5, 2.5, 3.5, 4.5, 5.0]],
                     index=idx, columns=list("ABCDEFGHIJKLMNOP"))
    vol = pd.DataFrame([[0.02] * 16], index=idx, columns=z.columns)
    vol.iloc[0, :3] = [0.01, 0.02, 0.04]  # A,B,C = plus bas z ; A moins volatil que C
    w = quantile_weights(z, quantile=0.2, vol=vol, invvol=True).iloc[0]
    assert w["A"] > w["B"] > w["C"] > 0
    assert abs(w[w > 0].sum() - 0.5) < 1e-12
    assert abs(w.sum()) < 1e-12 and abs(w.abs().sum() - 1.0) < 1e-12


def test_no_trade_band_reduces_turnover():
    """La bande d'hysteresis baisse le turnover et garde sum w=0, gross=1."""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=80, freq="D", tz="UTC")
    z = pd.DataFrame(rng.normal(size=(80, 12)), index=idx, columns=[f"S{i}" for i in range(12)])
    w0 = quantile_weights(z, quantile=0.2, band=0.0)
    w1 = quantile_weights(z, quantile=0.2, band=0.15)
    t0 = w0.diff().abs().sum(axis=1).iloc[10:].mean()
    t1 = w1.diff().abs().sum(axis=1).iloc[10:].mean()
    assert t0 > 0 and t1 < t0
    active = w1.abs().sum(axis=1) > 0
    assert np.allclose(w1[active].sum(axis=1), 0.0, atol=1e-9)
    assert np.allclose(w1[active].abs().sum(axis=1), 1.0, atol=1e-9)


def test_cap_bounds_weights():
    """cap borne |w_i| (invvol) et conserve dollar-neutralite / gross."""
    idx = pd.date_range("2024-01-01", periods=1, freq="D", tz="UTC")
    cols = list("ABCDEFGHIJKLMNOPQRST")
    z = pd.DataFrame([np.linspace(-2.0, 2.0, 20)], index=idx, columns=cols)
    vol = pd.DataFrame([[0.02] * 20], index=idx, columns=cols)
    vol.iloc[0, :6] = [0.005, 0.005, 0.005, 0.05, 0.05, 0.05]  # A,B,C tres basse vol
    w = quantile_weights(z, quantile=0.3, vol=vol, invvol=True, cap=0.10).iloc[0]
    assert w.abs().max() <= 0.10 + 1e-9
    assert abs(w[w > 0].sum() - 0.5) < 1e-9 and abs(w[w < 0].sum() + 0.5) < 1e-9
    assert abs(w.sum()) < 1e-9 and abs(w.abs().sum() - 1.0) < 1e-9


def test_v2_band_is_wired_and_reduces_turnover():
    """strategy_weights_v2 route bien band>0 vers quantile_weights (pas de cast int)."""
    rng = np.random.default_rng(11)
    idx = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
    syms = [f"S{i}" for i in range(12)]
    closes = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (60, 12)), axis=0),
                          index=idx, columns=syms)
    funding = pd.DataFrame(rng.normal(0.0003, 0.001, (60, 12)), index=idx, columns=syms)
    elig = pd.DataFrame(True, index=idx, columns=syms)
    w0 = strategy_weights_v2(funding, closes, elig, window=3, lag=0, scheme="quantile",
                             quantile=0.2, band=0.0)
    w1 = strategy_weights_v2(funding, closes, elig, window=3, lag=0, scheme="quantile",
                             quantile=0.2, band=0.15)
    assert not w0.equals(w1)
    t0 = w0.diff().abs().sum(axis=1).iloc[8:].mean()
    t1 = w1.diff().abs().sum(axis=1).iloc[8:].mean()
    assert t0 > 0 and t1 < t0


def test_vol_target_causal_and_bounded():
    """Vol targeting : echelle dans [0, max_lev], causale (choc futur ne change pas t)."""
    rng = np.random.default_rng(4)
    idx = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC")
    syms = [f"S{i}" for i in range(6)]
    rets = rng.normal(0.0, 0.03, size=(len(idx), 6))
    rets[60:75] *= 3.0  # regime volatil
    closes = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=syms)
    funding = pd.DataFrame(rng.normal(0.0001, 0.0002, size=(len(idx), 6)), index=idx, columns=syms)
    z = pd.DataFrame(rng.normal(size=(len(idx), 6)), index=idx, columns=syms)
    z = z.sub(z.mean(axis=1), axis=0)
    w = quantile_weights(z, quantile=0.33)  # n=6 -> k=1
    wt = apply_vol_target(w, closes, funding_billed=funding, target_vol=0.20, vol_window=20,
                          max_leverage=2.0)
    gross = wt.abs().sum(axis=1)
    assert gross.max() <= 2.0 + 1e-9
    assert np.allclose(wt.abs().sum(axis=1)[:19], 1.0, atol=1e-9)  # warm-up echelle 1
    # causalite : modifier les closes futurs ne change pas les poids passes
    c2 = closes.copy()
    c2.iloc[80:] *= 1.5
    wt2 = apply_vol_target(w, c2, funding_billed=funding, target_vol=0.20, vol_window=20)
    pd.testing.assert_frame_equal(wt.loc[idx[:80]], wt2.loc[idx[:80]])
    # la volatilite realisee de la strategie ciblee baisse en regime agite
    r = net_returns(wt, closes, funding_billed=funding)
    r0 = net_returns(w, closes, funding_billed=funding)
    assert r.iloc[80:].std() < r0.iloc[80:].std()


def test_pipeline_funding_convention_and_build_weights():
    """La convention 'next' facture f_{t+1} ; build_weights choisit le bon flux."""
    idx, syms, closes, funding, elig = make_frames(n=40, k=8)
    assert billed_funding(funding, "next").equals(funding.shift(-1))
    assert billed_funding(funding, "same").equals(funding)
    w, billed = build_weights({"window": 7, "scheme": "quantile", "quantile": 0.2,
                               "rebal": 1, "funding_convention": "next"}, funding, closes, elig)
    w_v0 = strategy_weights(funding, closes, elig, window=7, lag=1, scheme="quantile", quantile=0.2)
    pd.testing.assert_frame_equal(w, w_v0)  # pas de vol target -> memes poids
    assert billed.equals(funding.shift(-1))
    # aucun poids avant le warm-up (3 jours de funding + lag)
    assert (w.iloc[:4].abs().sum(axis=1) == 0).all()


def test_no_lookahead_v2_past_weights_unchanged():
    """v2 (band + invvol + vol target) : un choc futur ne change aucun poids passe."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC")
    syms = [f"S{i}" for i in range(10)]
    rets = rng.normal(0.0, 0.03, size=(len(idx), 10))
    closes = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=syms)
    funding = pd.DataFrame(rng.normal(0.0002, 0.0005, size=(len(idx), 10)), index=idx, columns=syms)
    elig = pd.DataFrame(True, index=idx, columns=syms)
    kw = dict(window=5, lag=0, scheme="quantile", quantile=0.2, invvol=True, band=0.1,
              vol_target=0.20, vt_window=20, funding_billed=funding.shift(-1))
    w0 = strategy_weights_v2(funding, closes, elig, **kw)
    t0 = 70
    c2 = closes.copy(); f2 = funding.copy()
    c2.iloc[t0 + 1:] *= 1.3
    f2.iloc[t0 + 1:] = f2.iloc[t0 + 1:] * 2.0 + 0.001
    w1 = strategy_weights_v2(f2, c2, elig, window=5, lag=0, scheme="quantile", quantile=0.2,
                             invvol=True, band=0.1, vol_target=0.20, vt_window=20,
                             funding_billed=f2.shift(-1))
    pd.testing.assert_frame_equal(w0.loc[idx[:t0]], w1.loc[idx[:t0]])
