"""Tests DUKA : données, coûts, signaux, poids, backtest, pas de look-ahead."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.duka.src.backtest import metrics_on, run_backtest
from approaches.duka.src.costs import SpreadCostModel
from approaches.duka.src.data import (DataBundle, MAX_ABS_RET, MIN_HISTORY, build_bundle,
                                      clean_bars, load_bundle, load_dev_panel)
from approaches.duka.src.evaluate import check_thresholds, subperiod_metrics
from approaches.duka.src.portfolio import PortfolioConfig, apply_band, build_weights
from approaches.duka.src.signals import (MAIN_HORIZONS, apply_stop, ewma_vol, horizon_returns,
                                         sign_score, zscore_score)
from approaches.duka.tests.conftest import gbm_closes, make_bundle, make_panel


# ---------- 1. données / DEV ----------

def test_load_dev_never_reads_holdout():
    p = load_dev_panel()
    assert p["ts"].max() <= pd.Timestamp("2018-12-31", tz="UTC")
    assert p["ts"].min() >= pd.Timestamp("2003-05-04", tz="UTC")
    assert len(p) > 200000


def test_clean_bars_rejects_corrupt_prints():
    idx = pd.date_range("2012-01-01", periods=6, freq="D", tz="UTC")
    closes = pd.Series([10.0, 10.1, 10.2, 10.3, 10.4, 10.5], index=idx)
    p = make_panel(pd.DataFrame({"X": closes}), spread_bps=1.0)
    # barre 2 : range 80 %
    p.loc[2, "high"] = p.loc[2, "low"] * 1.8
    # barre 3 : ask/close + 5 %
    p.loc[3, "ask_close"] = p.loc[3, "close"] * 1.05
    # barre 4 : saut > 20 %
    p.loc[4, "close"] = p.loc[3, "close"] * 1.5
    p.loc[4, ["open", "high", "low", "ask_close"]] = [p.loc[4, "close"]] * 3 + [p.loc[4, "close"] * 1.0001]
    c = clean_bars(p)
    v = c.set_index("ts")["valid"]
    assert not v.iloc[2] and not v.iloc[3] and not v.iloc[4]
    assert v.iloc[0] and v.iloc[1] and v.iloc[5]


def test_clean_bars_reanchors_after_three_rejects():
    idx = pd.date_range("2012-01-01", periods=8, freq="D", tz="UTC")
    p = make_panel(pd.DataFrame({"X": pd.Series([10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7], index=idx)}))
    # régime persistant : x1.5 pendant 4 barres -> 3 rejets puis ré-ancrage
    for k in range(3, 7):
        p.loc[k, ["open", "high", "low", "close", "ask_close"]] *= 1.5
    c = clean_bars(p)
    v = c.set_index("ts")["valid"]
    assert not v.iloc[3] and not v.iloc[4]
    assert v.iloc[5] and v.iloc[6]


def test_universe_is_filtered_by_cost_and_quality():
    p = load_dev_panel()
    b = build_bundle(p)
    keep = b.static_keep
    # tous les gardés ont un spread médian <= 10 bps et une vol dans [4 %, 40 %]
    ms = b.spread_bps.median(axis=0)
    assert (ms[keep[keep].index] <= 10.0 + 1e-9).all()
    assert keep.sum() >= 35
    # aucun crypto CFD conservé
    for bad in ("BTCUSD", "ETHUSD", "LTCUSD", "XAUXAG"):
        if bad in keep.index:
            assert not keep[bad]


# ---------- 2. coûts ----------

def test_cost_formula_exact():
    idx = pd.date_range("2012-01-01", periods=2, freq="D", tz="UTC")
    cols = ["A", "B"]
    w = pd.DataFrame([[0.5, -0.5], [0.5, 0.0]], index=idx, columns=cols)
    sp = pd.DataFrame(2.0, index=idx, columns=cols)
    cost = SpreadCostModel(slippage_bps=0.5, spread_factor=0.5).daily_cost(w, sp, mult=1.0)
    # jour 1 : établissement 0.5+0.5 = 1.0 de turnover ; coût unitaire = 0.5*2 + 0.5 = 1.5 bps
    assert cost.iloc[0] == pytest.approx(1.0 * 1.5 / 1e4)
    # jour 2 : sortie de B (0.5) -> 0.5 * 1.5 / 1e4
    assert cost.iloc[1] == pytest.approx(0.5 * 1.5 / 1e4)
    # stress x2 : les deux composantes doublées
    c2 = SpreadCostModel(slippage_bps=0.5, spread_factor=0.5).daily_cost(w, sp, mult=2.0)
    assert c2.iloc[0] == pytest.approx(2.0 * cost.iloc[0])


# ---------- 3. signaux ----------

def test_signals_use_past_only_and_shift_changes():
    closes = gbm_closes(n_dates=400, n_syms=3, seed=1)
    rets_h = horizon_returns(closes)
    sig = sign_score(rets_h, MAIN_HORIZONS)
    t = 300
    manual = np.mean([np.sign(closes.iloc[t] / closes.iloc[t - h] - 1) for h in MAIN_HORIZONS])
    assert sig.iloc[t, 0] == pytest.approx(manual)
    # décaler les features d'une barre change le signal (aux dates de retournement)
    sig_shift = sign_score({h: r.shift(1) for h, r in rets_h.items()}, MAIN_HORIZONS)
    assert not sig.equals(sig_shift)


def test_zscore_bounded_and_stop():
    closes = gbm_closes(n_dates=320, n_syms=2, seed=2)
    rets_h = horizon_returns(closes)
    sigma = ewma_vol(closes.pct_change())
    z = zscore_score(rets_h, sigma, MAIN_HORIZONS)
    assert z.abs().max().max() <= 1.0 + 1e-9
    s = pd.DataFrame(1.0, index=closes.index, columns=closes.columns)
    r = {21: pd.DataFrame(0.0, index=closes.index, columns=closes.columns)}
    r[21].iloc[-1] = -0.15
    stopped = apply_stop(s, r, horizon=21, threshold=0.10)
    assert stopped.iloc[-1, 0] == 0.0 and stopped.iloc[-2, 0] == 1.0


# ---------- 4. poids / risque ----------

def _cfg(**kw):
    base = dict(target_vol=0.10, vol_span=21, vol_min_periods=10, cov_window=21,
                band=0.0, rebalance_every=1, hold_days=10)
    base.update(kw)
    return PortfolioConfig(**base)


def test_band_holds_small_changes_and_trades_exits():
    idx = pd.date_range("2012-01-01", periods=4, freq="D", tz="UTC")
    tgt = pd.DataFrame([[0.05, 0.0], [0.052, 0.0], [0.0, 0.0], [0.0, 0.03]], index=idx, columns=["A", "B"])
    w = apply_band(tgt, band=0.5, nref=50, rebalance_every=1)  # seuil = 0.01
    assert w.iloc[0, 0] == pytest.approx(0.05)
    assert w.iloc[1, 0] == pytest.approx(0.05)   # +0.002 < seuil -> garde
    assert w.iloc[2, 0] == 0.0                   # sortie totale
    assert w.iloc[3, 1] == pytest.approx(0.03)   # entrée


def test_weights_causal_and_shifted_weights_differ():
    closes = gbm_closes(n_dates=420, n_syms=5, seed=3)
    b = make_bundle(closes, spread_bps=2.0)
    b.eligible = pd.DataFrame(True, index=b.dates, columns=b.symbols)
    sig = sign_score(horizon_returns(b.close_ff), MAIN_HORIZONS)
    cfg = _cfg()
    w, diag = build_weights(b, sig, cfg)
    assert (w.abs().sum(axis=1).max() <= cfg.gross_cap + 1e-9)
    assert (w.abs().max().max() <= cfg.w_cap + 1e-9)
    # perturbation des prix après t : les poids <= t ne changent pas
    t = 360
    b2 = type(b)(**{**b.__dict__}) if hasattr(b, "__dict__") else b
    b2.close_ff = b.close_ff.copy()
    b2.close_ff.iloc[t + 1:] *= 3.0
    sig2 = sign_score(horizon_returns(b2.close_ff), MAIN_HORIZONS)
    w2, _ = build_weights(b2, sig2, cfg)
    pd.testing.assert_frame_equal(w.iloc[:t + 1], w2.iloc[:t + 1])
    # décaler les features d'une barre change les poids
    sig3 = sig.shift(1).fillna(0.0)
    w3, _ = build_weights(b, sig3, cfg)
    assert not w.equals(w3)


def test_hold_missing_bar_then_exit():
    closes = gbm_closes(n_dates=300, n_syms=2, seed=4)
    b = make_bundle(closes, spread_bps=1.0)
    b.eligible = pd.DataFrame(True, index=b.dates, columns=b.symbols)
    sig = pd.DataFrame(1.0, index=b.dates, columns=b.symbols)
    # trou de 15 jours sur S0 à partir de t=200
    b.valid = b.valid.copy()
    b.valid.iloc[200:215, 0] = False
    cfg = _cfg(hold_days=10, target_vol=0.2)
    w, _ = build_weights(b, sig, cfg)
    assert w.iloc[205, 0] != 0.0        # gelé après 5 jours sans barre
    assert w.iloc[214, 0] == 0.0        # sorti après 10 jours (t=210 met le poids à 0? 200..209 gel)
    # après retour de barre, le poids revient
    assert w.iloc[215, 0] != 0.0


def test_vol_target_scaling_single_asset():
    rng = np.random.default_rng(5)
    idx = pd.date_range("2012-01-01", periods=400, freq="D", tz="UTC")
    r = 0.01 * rng.standard_normal((400, 1))
    closes = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=["A"])
    b = make_bundle(closes, spread_bps=1.0)
    b.eligible = pd.DataFrame(True, index=b.dates, columns=b.symbols)
    sig = pd.DataFrame(1.0, index=b.dates, columns=b.symbols)
    cfg = _cfg(target_vol=0.12, w_cap=10.0, gross_cap=100.0, vol_floor=0.01, vol_cap=5.0)
    w, diag = build_weights(b, sig, cfg)
    t = 350
    sigma = ewma_vol(b.close_ff.pct_change().where(lambda x: np.isfinite(x), 0.0),
                     span=21, min_periods=10, floor=0.01, cap=5.0)
    expected = 0.12 / sigma.iloc[t, 0]
    assert w.iloc[t, 0] == pytest.approx(float(expected), rel=0.02)


def test_cost_drag_reduces_net_sharpe():
    closes = gbm_closes(n_dates=420, n_syms=5, seed=6)
    b = make_bundle(closes, spread_bps=5.0)
    b.eligible = pd.DataFrame(True, index=b.dates, columns=b.symbols)
    sig = sign_score(horizon_returns(b.close_ff), MAIN_HORIZONS)
    w, _ = build_weights(b, sig, _cfg(band=0.0))
    r1 = run_backtest(w, b, n_trials=1, mult=1.0)
    r2 = run_backtest(w, b, n_trials=1, mult=2.0)
    assert r2.metrics["sharpe"] < r1.metrics["sharpe"]
    assert r2.metrics["ann_cost"] == pytest.approx(2 * r1.metrics["ann_cost"], rel=1e-9)
    assert r1.metrics["dsr"] <= 1.0 and r1.metrics["n_periods"] == len(b.dates)


def test_metrics_periods_252_and_thresholds():
    idx = pd.date_range("2012-01-01", periods=500, freq="D", tz="UTC")
    rng = np.random.default_rng(7)
    net = pd.Series(0.001 + 0.005 * rng.standard_normal(500), index=idx)
    w = pd.DataFrame(0.0, index=idx, columns=["A"])
    m = metrics_on(net, w, np.ones(len(idx), dtype=bool), n_trials=10)
    from socle.backtest.metrics import sharpe
    assert m["sharpe"] == pytest.approx(sharpe(net, periods=252))
    ok = check_thresholds({"sharpe": 1.0, "t_stat": 2.5, "dsr": 0.97, "max_drawdown": 0.2,
                           "sharpe_x2": 0.9, "turnover": 0.1})
    assert ok["pass"]
    bad = check_thresholds({"sharpe": 0.7, "t_stat": 2.5, "dsr": 0.97, "max_drawdown": 0.2,
                            "sharpe_x2": 0.9, "turnover": 0.1})
    assert not bad["pass"] and not bad["checks"]["sharpe_net>=0.8"]


def test_xs_rank_score_terciles():
    from approaches.duka.src.signals import xs_rank_score
    closes = gbm_closes(n_dates=400, n_syms=9, seed=8)
    rets_h = horizon_returns(closes)
    elig = pd.DataFrame(True, index=closes.index, columns=closes.columns)
    xs = xs_rank_score(rets_h, elig, horizon=21, quantile=1.0 / 3.0)
    t = 350
    row = xs.iloc[t]
    assert set(np.unique(row.values)).issubset({-1.0, 0.0, 1.0})
    assert (row == 1.0).sum() == 3 and (row == -1.0).sum() == 3
    assert rets_h[21].iloc[t][row == 1.0].mean() > rets_h[21].iloc[t][row == -1.0].mean()


def test_weekday_filter_and_symbols_filter():
    closes = gbm_closes(n_dates=520, n_syms=3, seed=9)
    p = make_panel(closes, spread_bps=1.0)
    b = build_bundle(p)
    from approaches.duka.src.experiments import Builder
    bu = Builder(b)
    eff = bu.effective_bundle({"calendar": "weekday"})
    assert (eff.dates.day_of_week < 5).all() and len(eff.dates) < len(b.dates)
    # filtre de symbols : éligibilité restreinte sans toucher au reste
    p2 = {"symbols_filter": ["S0", "S1"]}
    eff2 = bu.effective_bundle(p2)
    assert eff2.eligible["S2"].sum() == 0
    assert eff2.eligible[["S0", "S1"]].sum().sum() == b.eligible[["S0", "S1"]].sum().sum() > 0


def test_prereg_chain_and_budget():
    from socle.registry.trials import count_trials, verify_chain
    trials = "approaches/duka/trials.jsonl"
    assert verify_chain(trials)
    n = count_trials(trials)
    assert 18 <= n <= 40
    from socle.registry.trials import load_chain
    ids = [e["id"] for e in load_chain(trials)["entries"]]
    assert len(ids) == len(set(ids))
    assert "DUKA-E03" in ids and "DUKA-E18" in ids
