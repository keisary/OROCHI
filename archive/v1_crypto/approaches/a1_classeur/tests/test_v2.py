"""Tests v2 (deep) A1 : causalite des features, poids, overlay, nested tuning."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.a1_classeur.src import pipeline_v2 as p2
from approaches.a1_classeur.src.features import pivot
from approaches.a1_classeur.src.features_v2 import (build_feature_set, cumulative_future_funding)
from approaches.a1_classeur.src.portfolio_v2 import PortSpec, build_weights, held_weights, vol_scale
from approaches.a1_classeur.tests.conftest import make_panel


def _scores_wide(dates: pd.DatetimeIndex, n: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = [f"S{j:02d}" for j in range(n)]
    return pd.DataFrame(rng.normal(size=(len(dates), n)), index=dates, columns=cols)


# ---------------------------------------------------------------- features v2
def test_features_v2_past_unchanged_by_future():
    p = make_panel(n_symbols=8, n_days=220, seed=3)
    cut = p["ts"].unique()[150]
    a = build_features_v2_safe(p[p["ts"] <= cut])
    q = p.copy()
    fut = q["ts"] > cut
    for c in ("close", "high", "low", "open"):
        q.loc[fut, c] = q.loc[fut, c] * 1.7
    q.loc[fut, "quote_volume"] = q.loc[fut, "quote_volume"] * 3.0
    b = build_features_v2_safe(q)
    for k in a:
        va = a[k].loc[a[k].index <= cut]
        vb = b[k].reindex(index=va.index, columns=va.columns)
        np.testing.assert_allclose(va.to_numpy(float), vb.to_numpy(float), rtol=1e-10, atol=1e-12,
                                   equal_nan=True, err_msg=f"feature {k} depend du futur")


def build_features_v2_safe(panel):
    from approaches.a1_classeur.src.features_v2 import build_features_v2
    return build_features_v2(panel)


def test_cs_rank_is_cross_sectional_per_date():
    p = make_panel(n_symbols=10, n_days=60, seed=1)
    from approaches.a1_classeur.src.portfolio import eligibility
    elig = eligibility(p, top=50, min_history=30)
    from approaches.a1_classeur.src.features_v2 import cs_rank
    close = pivot(p, "close")
    r = cs_rank({"ret_1": close.pct_change()}, elig)["cs_ret_1"]
    row = r.iloc[-1].dropna()
    assert len(row) == 10
    assert row.max() == pytest.approx(1.0)
    assert row.min() == pytest.approx(0.1)
    assert ((r >= 0) | r.isna()).all().all()


def test_cumulative_future_funding_alignment():
    p = make_panel(n_symbols=4, n_days=60, seed=2)
    f = pivot(p, "funding", agg="sum")
    h1 = cumulative_future_funding(p, 1)
    np.testing.assert_allclose(h1.to_numpy(float), f.to_numpy(float), equal_nan=True)
    h7 = cumulative_future_funding(p, 7)
    expected = sum(f.shift(-k) for k in range(7))
    np.testing.assert_allclose(h7.to_numpy(float), expected.to_numpy(float), equal_nan=True)
    # la derniere ligne n'a pas de futur complet -> NaN
    assert np.isnan(h7.iloc[-1].to_numpy(float)).all()


# ---------------------------------------------------------------- poids
def test_rank_weights_dollar_neutral_capped():
    dates = pd.date_range("2021-01-01", periods=30, freq="D", tz="UTC")
    dates = dates[dates.day_of_week < 5]
    s = _scores_wide(dates, 40, seed=3)
    elig = pd.DataFrame(True, index=dates, columns=s.columns)
    closes = pd.DataFrame(1.0, index=dates, columns=s.columns)
    spec = PortSpec(mode="rank", rebalance=1, cap=0.04, vol_target=None, beta_neutral=False)
    w = build_weights(s, elig, closes, spec)
    for ts in dates:
        row = w.loc[ts]
        assert abs(row.sum()) < 1e-9
        assert row.abs().sum() == pytest.approx(1.0, abs=1e-9)
        assert row.abs().max() <= 0.04 + 1e-9
    # sans plafond, les poids les plus eleves vont au score le plus eleve
    w_free = build_weights(s, elig, closes, PortSpec(mode="rank", rebalance=1, cap=None,
                                                     vol_target=None, beta_neutral=False))
    ts = dates[0]
    assert w_free.loc[ts].idxmax() == s.loc[ts].idxmax()
    assert w_free.loc[ts].idxmin() == s.loc[ts].idxmin()


def test_decile_weights_v2():
    dates = pd.date_range("2021-01-01", periods=10, freq="D", tz="UTC")
    s = _scores_wide(dates, 20)
    elig = pd.DataFrame(True, index=dates, columns=s.columns)
    closes = pd.DataFrame(1.0, index=dates, columns=s.columns)
    w = build_weights(s, elig, closes, PortSpec(mode="decile", rebalance=1, cap=None, vol_target=None))
    row = w.iloc[0]
    assert (row > 0).sum() == 2 and (row < 0).sum() == 2
    assert row.max() == pytest.approx(0.25)
    assert row.min() == pytest.approx(-0.25)


def test_rebalance_cuts_turnover():
    dates = pd.date_range("2021-01-01", periods=80, freq="D", tz="UTC")
    s = _scores_wide(dates, 20)
    elig = pd.DataFrame(True, index=dates, columns=s.columns)
    closes = pd.DataFrame(1.0, index=dates, columns=s.columns)
    w1 = build_weights(s, elig, closes, PortSpec(mode="rank", rebalance=1, cap=0.05, vol_target=None))
    w5 = build_weights(s, elig, closes, PortSpec(mode="rank", rebalance=5, cap=0.05, vol_target=None))

    def tv(w):
        return float(w.diff().abs().sum(axis=1).iloc[1:].mean())

    assert tv(w5) < 0.35 * tv(w1)
    # les poids ne changent pas les jours hors rebalance
    chg = w5.diff().abs().sum(axis=1).iloc[1:]
    assert (chg.iloc[[i for i in range(len(chg)) if (i + 1) % 5 != 0]] < 1e-12).all()


def test_band_blocks_small_trades():
    dates = pd.date_range("2021-01-01", periods=40, freq="D", tz="UTC")
    rng = np.random.default_rng(5)
    s = pd.DataFrame(rng.normal(size=(len(dates), 20)), index=dates,
                     columns=[f"S{j:02d}" for j in range(20)])
    elig = pd.DataFrame(True, index=dates, columns=s.columns)
    closes = pd.DataFrame(1.0, index=dates, columns=s.columns)
    spec_band = PortSpec(mode="rank", rebalance=1, cap=0.05, vol_target=None, band=0.02)
    w_band = build_weights(s, elig, closes, spec_band)
    spec_free = PortSpec(mode="rank", rebalance=1, cap=0.05, vol_target=None)
    w_free = build_weights(s, elig, closes, spec_free)
    tv = lambda w: float(w.diff().abs().sum(axis=1).iloc[1:].mean())  # noqa: E731
    assert tv(w_free) > 0.1
    assert tv(w_band) <= tv(w_free)


def test_weights_causal_truncation():
    dates = pd.date_range("2021-01-01", periods=60, freq="D", tz="UTC")
    s = _scores_wide(dates, 20)
    elig = pd.DataFrame(True, index=dates, columns=s.columns)
    rng = np.random.default_rng(3)
    closes = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.03, (len(dates), 20)), axis=0),
                          index=dates, columns=s.columns)
    spec = PortSpec(mode="rank", rebalance=5, cap=0.05, vol_target=0.25, beta_neutral=False)
    w_full = build_weights(s, elig, closes, spec)
    cut = dates[40]
    w_trunc = build_weights(s[s.index <= cut], elig[elig.index <= cut], closes[closes.index <= cut], spec)
    np.testing.assert_allclose(w_full.loc[:cut].to_numpy(), w_trunc.to_numpy(), atol=1e-12)


def test_vol_target_causal_and_effective():
    dates = pd.date_range("2021-01-01", periods=200, freq="D", tz="UTC")
    s = _scores_wide(dates, 20)
    elig = pd.DataFrame(True, index=dates, columns=s.columns)
    rng = np.random.default_rng(11)
    rets = rng.normal(0.0, 0.05, (len(dates), 20))
    closes = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=dates, columns=s.columns)
    spec_no = PortSpec(mode="rank", rebalance=1, cap=0.05, vol_target=None)
    spec_vt = PortSpec(mode="rank", rebalance=1, cap=0.05, vol_target=0.20, vol_lookback=20, k_max=1.0)
    held = held_weights(s, elig, spec_no)
    k = vol_scale(held, closes, spec_vt)
    assert k.iloc[:10].eq(0.0).all()          # pas d'historique -> pas d'exposition
    assert k.max() <= 1.0 + 1e-12
    # causalite : tronquer les prix ne change pas k avant la coupure
    cut = dates[120]
    k_trunc = vol_scale(held.loc[:cut], closes.loc[:cut].astype(float), spec_vt)
    np.testing.assert_allclose(k.loc[:cut].to_numpy(), k_trunc.to_numpy(), atol=1e-12)
    # la vol realisee du portefeuille scale est plus basse que sans overlay
    w_no = build_weights(s, elig, closes, spec_no)
    w_vt = build_weights(s, elig, closes, spec_vt)
    ret_prev = closes.pct_change().fillna(0.0)
    r_no = (w_no.shift(1) * ret_prev).sum(axis=1).iloc[30:]
    r_vt = (w_vt.shift(1) * ret_prev).sum(axis=1).iloc[30:]
    assert r_vt.std() < r_no.std()
    assert w_vt.abs().sum(axis=1).iloc[30:].mean() < 1.0


def test_beta_hedge_neutralises_beta():
    dates = pd.date_range("2021-01-01", periods=10, freq="D", tz="UTC")
    cols = ["BTCUSDT"] + [f"S{j:02d}" for j in range(10)]
    rng = np.random.default_rng(8)
    s = pd.DataFrame(rng.normal(size=(len(dates), len(cols))), index=dates, columns=cols)
    s["BTCUSDT"] = -10.0                       # BTC toujours short (score bas)
    elig = pd.DataFrame(True, index=dates, columns=cols)
    closes = pd.DataFrame(1.0, index=dates, columns=cols)
    beta = pd.DataFrame(1.5, index=dates, columns=cols)
    beta["BTCUSDT"] = 1.0
    spec = PortSpec(mode="rank", rebalance=1, cap=0.05, vol_target=None, beta_neutral=True)
    w = build_weights(s, elig, closes, spec, beta=beta)
    row = w.iloc[0]
    assert abs(float(np.dot(row.to_numpy(), beta.iloc[0].to_numpy()))) < 1e-9
    assert abs(row.abs().sum() - 1.0) < 1e-9


def test_no_lookahead_shift_changes_weights():
    dates = pd.date_range("2021-01-01", periods=40, freq="D", tz="UTC")
    s = _scores_wide(dates, 20)
    elig = pd.DataFrame(True, index=dates, columns=s.columns)
    closes = pd.DataFrame(1.0, index=dates, columns=s.columns)
    spec = PortSpec(mode="rank", rebalance=5, cap=0.05, vol_target=None)
    w = build_weights(s, elig, closes, spec)
    w_shift = build_weights(s.shift(1), elig, closes, spec)
    assert np.abs(w.to_numpy() - w_shift.to_numpy()).max() > 1e-6


# ---------------------------------------------------------------- dataset + labels
def test_net_label_differs_from_raw():
    p = make_panel(n_symbols=10, n_days=320, seed=4)
    ds = p2.make_dataset(p, cutoff="2021-01-01", top=50, min_history=30)
    raw = p2.label_matrix(ds, 7, net=False)
    net = p2.label_matrix(ds, 7, net=True)
    assert raw.shape == net.shape
    diff = (raw - net).abs().to_numpy()
    assert np.nanmax(diff) > 1e-6
    a = p2.label_array(ds, 7, False)
    assert a.shape[0] == len(ds.X)
    assert np.isfinite(a).mean() > 0.5


def test_nested_tuning_uses_only_train():
    """Le choix imbrique du fold 1 ne doit pas dependre des prix posterieurs a son test."""
    p = make_panel(n_symbols=16, n_days=640, seed=12)
    ds = p2.make_dataset(p, cutoff="2021-12-01", top=50, min_history=30)
    cfg = {"model": "nested", "feat_set": "v2", "h": 7, "net_label": False, "seeds": [42],
           "nested": {"grid": [{"h": 5, "params": {"num_leaves": 15}},
                               {"h": 7, "params": {"num_leaves": 15}}],
                      "inner_val_days": 120, "purge": 7}}
    sc_a, chosen_a = p2.nested_scores(ds, cfg, 42)
    # premier fold
    f = chosen_a[0]["fold"]
    test_start = ds.dates[f[2]]
    test_end = ds.dates[f[3] - 1]
    q = p.copy()
    fut = q["ts"] > test_end
    for c in ("close", "high", "low", "open"):
        q.loc[fut, c] = q.loc[fut, c] * 1.5
    ds_b = p2.make_dataset(q, cutoff="2021-12-01", top=50, min_history=30)
    sc_b, chosen_b = p2.nested_scores(ds_b, cfg, 42)
    assert chosen_a[0]["chosen"] == chosen_b[0]["chosen"]
    assert chosen_a[0]["inner"] == chosen_b[0]["inner"]
    win = ds.dates[int(test_start == test_start):]
    va = sc_a.loc[test_start:test_end]
    vb = sc_b.loc[test_start:test_end]
    np.testing.assert_allclose(va.to_numpy(float), vb.to_numpy(float), equal_nan=True, atol=1e-10)
    # et les scores hors fenetre test restent NaN
    assert np.isnan(sc_a.loc[:ds.dates[f[1]]].to_numpy(float)).all()
