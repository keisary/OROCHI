"""Tests DUKA1H — fonctions pures + absence de look-ahead (≥ 8 tests)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.duka1h.src import weights as W
from approaches.duka1h.src.config import N_TRIALS_TOTAL, US_INDEX
from approaches.duka1h.src.costs import hourly_cost, leg_cost_bps
from approaches.duka1h.src.data import clean_bars, daily_close, load_spread_proxy
from approaches.duka1h.src.evaluate import compute_pnl, gross_hourly, daily_sum, nested_select, summarize
from approaches.duka1h.src.risk import vol_target_scale, apply_daily_scale
from approaches.duka1h.src.sessions import build_windows, session_table, weekend_first_bar_mask
from approaches.duka1h.tests.conftest import make_synthetic


# ---------------------------------------------------------------- 1. nettoyage
def test_clean_bars_flags_bad_ohlc_and_range():
    ts = pd.date_range("2020-01-01", periods=3, freq="h", tz="UTC")
    panel = pd.DataFrame({
        "ts": list(ts), "symbol": ["A", "A", "A"],
        "open": [10.0, 10.0, 10.0], "high": [10.2, 9.0, 16.0], "low": [9.9, 9.5, 9.9],
        "close": [10.1, 9.8, 10.0], "volume": [1.0, 1.0, 1.0],
    })
    p = clean_bars(panel)
    # barre 0 valide ; barre 1 high < low ; barre 2 range 16/9.9-1 = 61% > 50 %
    assert list(p["valid"]) == [True, False, False]
    assert np.isnan(p["close_clean"].iloc[1]) and np.isnan(p["close_clean"].iloc[2])


def test_jump_filter_reanchor_after_three_rejects():
    ts = pd.date_range("2020-01-01", periods=6, freq="h", tz="UTC")
    # 10, 10, 13 (+30 %), 16.9 (+30 %), 22 (+30 %) puis 22.5
    c = [10.0, 10.0, 13.0, 16.9, 22.0, 22.5]
    panel = pd.DataFrame({
        "ts": list(ts), "symbol": ["A"] * 6,
        "open": c, "high": [x * 1.001 for x in c], "low": [x * 0.999 for x in c],
        "close": c, "volume": [1.0] * 6,
    })
    p = clean_bars(panel)
    # 1re barre valide (ancre) ; 2e valide (même close) ; 13, 16.9 rejetées ;
    # 22.0 = 3e rejet consécutif -> ré-ancrage -> valide ; 22.5 valide.
    assert list(p["valid"]) == [True, True, False, False, True, True]


def test_spread_proxy_dev_only(real_wide):
    sp = load_spread_proxy()
    assert {"EURUSD", "USA500.IDXUSD", "XAUUSD"}.issubset(set(sp.index))
    assert "XAGAUD" not in sp.index  # pas de spread daily en DEV -> exclu
    assert bool((sp > 0).all())
    assert 0.2 < sp["EURUSD"] < 1.0  # ~0.36 bps en DEV
    assert sp["USA500.IDXUSD"] < 5.0


# ---------------------------------------------------------------- 2. sessions / overnight
def test_session_table_and_overnight_exactness(real_wide):
    s = "USA500.IDXUSD"
    t = session_table(real_wide, s, W.spec_for(s))
    assert len(t) > 1000
    assert (t["n"] == 7).all()
    wt = W.w_overnight(real_wide, [s], 1.0)
    g = gross_hourly(wt, real_wide)
    # chaque fenêtre overnight doit rendre exactement open(t+1)/close(t)-1 (à 1e-4 près)
    errs = []
    for i in range(1, min(len(t), 60)):
        a = real_wide.ts.searchsorted(t.iloc[i - 1]["end_ts"])
        b = real_wide.ts.searchsorted(t.iloc[i]["start_ts"])
        eng = g.iloc[a:b + 1].sum()
        ref = t["open"].iloc[i] / t["close"].iloc[i - 1] - 1.0
        errs.append(abs(eng - ref))
    assert max(errs) < 2e-4


def test_overnight_intraday_masks_are_complementary(real_wide):
    s = "USA500.IDXUSD"
    win = build_windows(real_wide, s, W.spec_for(s))
    t = win.table
    assert win.overnight_mask.sum() > 0 and win.intraday_mask.sum() > 0
    # une barre de séance n'est jamais une barre de fenêtre overnight
    assert not (win.overnight_mask & win.intraday_mask).any()
    # la barre de sortie (exit) est exactement la 1re barre de la séance suivante
    exit_idx = np.where(win.exit_mask)[0]
    starts = set(real_wide.ts.searchsorted(t["start_ts"].iloc[1:].to_numpy()).tolist())
    assert set(exit_idx.tolist()).issubset(starts | {exit_idx[-1]})


def test_weekend_mask_only_sunday_first_bar(real_wide):
    s = "EURUSD"
    m = weekend_first_bar_mask(real_wide, s)
    idx = np.where(m)[0]
    assert len(idx) > 200
    ts = real_wide.ts[idx]
    assert (ts.tz_convert("UTC").day_of_week == 6).all()
    # la barre précédente n'est jamais un dimanche
    prev = real_wide.ts[idx - 1]
    assert not (prev.tz_convert("UTC").day_of_week == 6).any()
    wg, wi = W.w_weekend_short(real_wide, [s], 1.0)
    assert wi.abs().to_numpy().sum() == 0.0
    assert np.isclose(wg.abs().sum(axis=1).iloc[idx].mean(), 1.0)


# ---------------------------------------------------------------- 3. no look-ahead
def _perturb_after(wide, cutoff: pd.Timestamp, factor: float = 1.7):
    """Multiplie par `factor` tous les prix APRÈS cutoff (close_ff et open_)."""
    after = wide.ts > cutoff
    close = wide.close_ff.copy()
    open_ = wide.open_.copy()
    close.loc[after, :] = close.loc[after, :] * factor
    open_.loc[after, :] = open_.loc[after, :] * factor
    ret = close.pct_change()
    ret = ret.where(np.isfinite(ret), 0.0)
    return type(wide)(ts=wide.ts, symbols=wide.symbols, close_ff=close, open_=open_, ret=ret,
                      valid=wide.valid, spread_bps=wide.spread_bps, n_rows=wide.n_rows)


def test_no_lookahead_future_prices_do_not_change_past_weights(real_wide):
    """Perturber tous les prix après T ne doit pas modifier les poids ≤ T."""
    cutoff = pd.Timestamp("2018-06-15 12:00", tz="UTC")
    pert = _perturb_after(real_wide, cutoff)
    us = [s for s in US_INDEX if s in real_wide.symbols]
    builders = {
        "overnight": lambda w: W.w_overnight(w, us, 0.5),
        "overnight_trend": lambda w: W.w_overnight(w, us, 0.5, trend=200),
        "overnight_cond": lambda w: W.w_overnight(w, us, 0.5, cond="prev_intra_neg"),
        "gao": lambda w: W.w_gao(w, us, 1.0, mode="long_short"),
    }
    for name, fn in builders.items():
        a_g, a_i = fn(real_wide)
        b_g, b_i = fn(pert)
        upto = real_wide.ts <= cutoff
        # les poids décidés avant T ne bougent pas (au-delà, la séance en cours peut différer)
        assert np.allclose(a_g.loc[upto].to_numpy(), b_g.loc[upto].to_numpy()), name
        assert np.allclose(a_i.loc[upto].to_numpy(), b_i.loc[upto].to_numpy()), name


def test_no_lookahead_tsmom_and_xsmom_weights(real_wide):
    cutoff = pd.Timestamp("2018-06-15 12:00", tz="UTC")
    pert = _perturb_after(real_wide, cutoff)
    fx = [s for s in real_wide.symbols if len(s) == 6 and s[:3] == "EUR" and s[3:] == "USD"]
    idx = ["USA500.IDXUSD", "USA30.IDXUSD", "DEU.IDXEUR"]
    for fn in (lambda w: W.w_tsmom_daily(w, fx, 5), lambda w: W.w_xsmom(w, idx, 5, 2, 2, rebal=5),
               lambda w: W.w_tsmom_daily(w, fx, 1, sign_mult=-1.0)):
        a_g, _ = fn(real_wide)
        b_g, _ = fn(pert)
        upto = real_wide.ts <= cutoff
        assert np.allclose(a_g.loc[upto].to_numpy(), b_g.loc[upto].to_numpy())


def test_daily_close_ignores_prices_after_anchor(real_wide):
    """daily_close(d) ne doit pas dépendre des prix après 22:00 UTC du jour d."""
    dc = daily_close(real_wide)
    d = pd.Timestamp("2019-03-14", tz="UTC")
    pert = _perturb_after(real_wide, d + pd.Timedelta(hours=22), factor=3.0)
    dc2 = daily_close(pert)
    assert np.isclose(dc.loc[d, "EURUSD"], dc2.loc[d, "EURUSD"])
    assert np.isclose(dc.loc[d, "USA500.IDXUSD"], dc2.loc[d, "USA500.IDXUSD"])
    # et la veille non plus
    assert np.isclose(dc.loc[d - pd.Timedelta(days=1), "EURUSD"], dc2.loc[d - pd.Timedelta(days=1), "EURUSD"])


def test_gao_signal_uses_first_hour_only(real_wide):
    """Le poids de la dernière heure ne dépend que de la 1re heure (pas de la dernière)."""
    us = ["USA500.IDXUSD"]
    cutoff = pd.Timestamp("2019-07-10 14:00", tz="UTC")  # 10:00 ET : après la 1re heure
    pert = _perturb_after(real_wide, cutoff, factor=5.0)
    a_g, a_i = W.w_gao(real_wide, us, 1.0, mode="long_short")
    b_g, b_i = W.w_gao(pert, us, 1.0, mode="long_short")
    # le signal de la séance du 10 juillet (dernière heure) est déjà fixé à 10:00 ET
    day = pd.Timestamp("2019-07-10", tz="UTC").date()
    mask = (real_wide.ts.date == day)
    assert np.allclose(a_i.loc[mask].to_numpy(), b_i.loc[mask].to_numpy())
    assert a_g.abs().to_numpy().sum() == 0.0  # entrée à l'open, pas de gap détenu


# ---------------------------------------------------------------- 4. coûts / turnover
def test_two_layer_identity_and_cost_roundtrip(synthetic):
    s = "USA500.IDXUSD"
    n = len(synthetic.ts)
    hold = pd.DataFrame(0.0, index=synthetic.ts, columns=[s])
    hold.iloc[10:20] = 1.0
    pnl = compute_pnl(hold, synthetic, leg_cost_bps(synthetic.spread_bps))
    c = float(leg_cost_bps(synthetic.spread_bps)[s])
    # aller simple : 1 unité entrée + 1 unité sortie = turnover 2
    assert np.isclose(pnl["turnover_day"].sum(), 2.0)
    assert np.isclose(pnl["cost_h"].sum(), 2.0 * c / 1e4)
    # le brut deux couches ≈ close-to-close sur la période de détention
    ref = synthetic.close_ff[s].iloc[20] / synthetic.close_ff[s].iloc[9] - 1.0
    assert abs(pnl["gross_h"].sum() - ref) < 1e-4


def test_cost_charged_on_entry_and_exit_only(synthetic):
    s = "USA500.IDXUSD"
    wg = pd.DataFrame(0.0, index=synthetic.ts, columns=[s])
    wi = pd.DataFrame(0.0, index=synthetic.ts, columns=[s])
    wg.iloc[5] = 1.0  # gap détenu sur la barre 5 (entrée à la clôture de la barre 4)
    wi.iloc[5] = 1.0
    wg.iloc[6] = 1.0  # sortie à l'open de la barre 6 (gap) puis flat
    c = float(leg_cost_bps(synthetic.spread_bps)[s])
    pnl = compute_pnl((wg, wi), synthetic, leg_cost_bps(synthetic.spread_bps))
    assert np.isclose(pnl["turnover_day"].sum(), 2.0)
    assert np.isclose(pnl["cost_h"].sum(), 2.0 * c / 1e4)


def test_hourly_cost_vanilla():
    idx = pd.date_range("2020-01-01", periods=4, freq="h", tz="UTC")
    w = pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0]}, index=idx)
    c = pd.Series({"A": 2.0})
    cost = hourly_cost(w, c)
    assert np.isclose(cost.sum(), 2.0 * 2.0 / 1e4)  # 1 entrée + 1 sortie à 2 bps


def test_daily_sum_covers_all_calendar_days(synthetic):
    s = "USA500.IDXUSD"
    w = pd.DataFrame(0.0, index=synthetic.ts, columns=[s])
    w.iloc[0:24] = 1.0
    pnl = compute_pnl(w, synthetic, leg_cost_bps(synthetic.spread_bps))
    assert len(pnl["daily_net"]) == 2192  # 2015-2020
    assert pnl["daily_net"].sum() != 0.0


# ---------------------------------------------------------------- 5. métriques / nested / risk
def test_metrics_bounds_and_dsr(synthetic):
    s = "USA500.IDXUSD"
    w = pd.DataFrame(0.0, index=synthetic.ts, columns=[s])
    w.iloc[:] = 1.0
    pnl = compute_pnl(w, synthetic, leg_cost_bps(synthetic.spread_bps))
    m = summarize(pnl["daily_net"], pnl["turnover_day"], pnl["daily_gross"], pnl["daily_cost"], n_trials=N_TRIALS_TOTAL)
    assert 0.0 <= m["dsr"] <= 1.0
    assert m["max_drawdown"] >= 0.0
    assert m["n_periods"] == 2192
    assert m["turnover"] < 0.01  # buy&hold : un seul aller
    assert np.isfinite(m["breakeven_cost_mult"])


def test_nested_select_uses_train_only():
    idx = pd.date_range("2015-01-01", periods=600, freq="D", tz="UTC")
    rng = np.random.default_rng(3)
    good = pd.Series(rng.normal(0.001, 0.01, 600), index=idx)
    bad = pd.Series(rng.normal(-0.001, 0.01, 600), index=idx)
    t = pd.Series(0.1, index=idx)
    res = nested_select({"good": good, "bad": bad}, {"good": t, "bad": t}, train=252, test=63)
    assert sum(res["counts"].values()) == len(res["choices"])
    assert res["counts"]["good"] > res["counts"]["bad"]
    # perturber la seconde moitié ne change pas les choix de la première moitié
    good2 = good.copy()
    good2.iloc[400:] = -0.05
    res2 = nested_select({"good": good2, "bad": bad}, {"good": t, "bad": t}, train=252, test=63)
    c1 = [(c["config"], c["test_start"]) for c in res["choices"] if c["test_end"] <= 400]
    c2 = [(c["config"], c["test_start"]) for c in res2["choices"] if c["test_end"] <= 400]
    assert c1 == c2


def test_vol_target_is_causal_and_bounded():
    idx = pd.date_range("2015-01-01", periods=300, freq="D", tz="UTC")
    g = pd.Series(0.001, index=idx)
    g.iloc[200:] = 0.05
    k = vol_target_scale(g, target=0.10, lam=0.94, cap=2.0, floor=0.04)
    assert k.between(0.0, 2.0).all()
    # l'échelle du jour 200 ne doit pas dépendre du rendement du jour 200
    g2 = g.copy()
    g2.iloc[200] = -0.5
    k2 = vol_target_scale(g2, target=0.10, lam=0.94, cap=2.0, floor=0.04)
    assert np.isclose(k.iloc[200], k2.iloc[200])


def test_apply_daily_scale_on_grid(synthetic):
    s = "USA500.IDXUSD"
    wg = pd.DataFrame(1.0, index=synthetic.ts, columns=[s])
    scale = pd.Series(0.5, index=pd.date_range("2020-01-01", periods=60, freq="D", tz="UTC"))
    out = apply_daily_scale(synthetic, wg, scale)
    assert np.isclose(out.iloc[30, 0], 0.5)
