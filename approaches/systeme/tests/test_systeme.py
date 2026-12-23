"""Tests du système composite : causalité, overlays, gating, moteur, trials."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from approaches.systeme.src.data import DEFAULT_STORE, DEV_END, load_panel, prepare, truncate_dev
from approaches.systeme.src.evaluate import BASE_COST, oos_mask
from approaches.systeme.src.experts import (
    carry_weights, expert_returns, momentum_weights, reversal_weights,
)
from approaches.systeme.src.gating import gated_weights, learn_fold_gates, static_weights
from approaches.systeme.src.overlay import risk_overlay
from approaches.systeme.src.regime import (
    build_regime_features, fit_gaussian_hmm, fold_regime_models, hmm_filter_probs,
)
from socle.backtest.engine import run_panel_backtest
from socle.backtest.walkforward import purged_splits

REPO = Path(__file__).resolve().parents[3]
TRIALS = REPO / "approaches" / "systeme" / "trials.jsonl"


def _synthetic_panel(n_days: int = 160, n_sym: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D", tz="UTC")
    rows = []
    for i, s in enumerate([f"S{k:02d}" for k in range(n_sym)]):
        r = rng.normal(0.0005, 0.03, n_days)
        close = 100.0 * np.cumprod(1.0 + r)
        qv = rng.lognormal(mean=10 + 0.1 * i, sigma=0.3, size=n_days)
        fund = rng.normal(0.0002, 0.0004, n_days)
        for t in range(n_days):
            rows.append({"ts": dates[t], "symbol": s, "open": close[t], "high": close[t] * 1.01,
                         "low": close[t] * 0.99, "close": close[t], "volume": 1.0,
                         "quote_volume": qv[t], "trades": 10, "taker_buy_base": 0.5,
                         "taker_buy_quote": 0.5 * qv[t], "funding": fund[t]})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synth():
    return prepare(_synthetic_panel())


def test_no_lookahead_experts(synth):
    """Tronquer le futur ne change pas les poids passés (momentum, carry, reversal, elig)."""
    panel = _synthetic_panel(n_days=160)
    cut = pd.Timestamp("2020-04-01", tz="UTC")
    full = prepare(panel)
    part = prepare(panel[panel["ts"] <= cut].reset_index(drop=True))
    pairs = [
        (momentum_weights(full["close"], full["elig"], 30),
         momentum_weights(part["close"], part["elig"], 30)),
        (reversal_weights(full["close"], full["elig"]),
         reversal_weights(part["close"], part["elig"])),
        (carry_weights(full["funding"], full["elig"]),
         carry_weights(part["funding"], part["elig"])),
    ]
    for wf, wp in pairs:
        np.testing.assert_allclose(wf.loc[:cut, wp.columns].to_numpy(), wp.to_numpy(),
                                   rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        full["elig"].loc[:cut, part["elig"].columns].to_numpy(),
        part["elig"].to_numpy(),
    )


def test_momentum_equals_socle_tsmom_on_real_slice():
    """Notre momentum_weights ≡ tsmom_30 du socle (même règle d'univers et de normalisation)."""
    from socle.baselines.rules import tsmom
    panel = truncate_dev(load_panel(DEFAULT_STORE), end="2021-03-31")
    data = prepare(panel)
    w1 = momentum_weights(data["close"], data["elig"], 30)
    w0 = tsmom(panel, 30).reindex(index=w1.index, columns=w1.columns).fillna(0.0)
    w0 = w0.where(data["elig"], 0.0)
    den = w0.abs().sum(axis=1).replace(0.0, np.nan)
    w0 = w0.div(den, axis=0).fillna(0.0)
    np.testing.assert_allclose(w1.to_numpy(), w0.to_numpy(), rtol=0, atol=1e-12)


def test_hmm_filter_is_causal_and_persistent():
    """Filtre HMM : modifier les observations futures ne change pas les probas passées."""
    rng = np.random.default_rng(1)
    n, burn = 600, 300
    vol = np.concatenate([np.full(150, 0.3), np.full(n - 150, 1.2)])
    x = np.column_stack([rng.normal(0, 1, n) * vol / 100.0, np.log(vol) + rng.normal(0, 0.05, n)])
    mu0 = x[:burn].mean(0)
    sd0 = x[:burn].std(0) + 1e-9
    params = fit_gaussian_hmm((x[:burn] - mu0) / sd0, n_states=2, seed=0)
    z = (x - mu0) / sd0
    p_full = hmm_filter_probs(z, params)
    x2 = z.copy()
    x2[burn:] = -x2[burn:] + 5.0     # futur entièrement modifié
    p_mod = hmm_filter_probs(x2, params)
    np.testing.assert_allclose(p_full[: burn + 1], p_mod[: burn + 1], rtol=0, atol=1e-12)
    # états ordonnés (dernier = vol haute) : après le train, l'état haute vol domine
    assert p_full[burn:, 1].mean() > 0.6
    assert 0.8 <= params["A"][0, 0] <= 1.0


def test_regime_fit_on_train_only(synth):
    """Les folds HMM sont ajustés sur le train seul : changer les prix futurs ne change
    ni les params ni les probas live du fold (donc gating inchangé)."""
    dates = synth["dates"]
    obs, trend, mvol = build_regime_features(synth)
    splits = list(purged_splits(len(dates), 60, 30, 7))
    f1 = fold_regime_models(obs, trend, mvol, splits, kind="hmm", n_states=2, seed=0)
    # perturbation du futur après le 1er test_start
    obs2 = obs.copy()
    obs2[60 + 7 + 5:] += 3.0
    f2 = fold_regime_models(obs2, trend, mvol, splits, kind="hmm", n_states=2, seed=0)
    np.testing.assert_allclose(f1[0]["params"]["mu"], f2[0]["params"]["mu"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(f1[0]["live_probs"][:6], f2[0]["live_probs"][:6], rtol=0, atol=1e-12)


def test_gating_uses_train_only_and_shrinks(synth):
    """Gates : non négatifs, somme ≤ 1, indépendants des rendements de la fenêtre test."""
    dates = synth["dates"]
    rng = np.random.default_rng(3)
    E = ["a", "b", "c"]
    experts = {e: pd.DataFrame(rng.normal(0, 0.01, (len(dates), 5)), index=dates,
                               columns=list("VWXYZ")) for e in E}
    rets = pd.DataFrame({e: rng.normal(0.001, 0.01, len(dates)) for e in E}, index=dates)
    fold = {"tr_s": 40, "tr_e": 100, "te_s": 107, "te_e": 130,
            "train_probs": np.column_stack([np.linspace(1, 0, 60), np.linspace(0, 1, 60)]),
            "live_probs": np.column_stack([np.linspace(0, 1, 30), np.linspace(1, 0, 30)])}
    gates = learn_fold_gates(rets, fold, 2, shrink=0.3)
    assert gates.shape == (2, 3)
    assert np.all(gates >= 0) and np.all(gates.sum(axis=1) <= 1.0 + 1e-9)
    w1, _ = gated_weights(experts, rets, [fold], dates, experts["a"].columns, 2,
                          warmup_alloc={e: 1 / 3 for e in E}, shrink=0.3)
    rets2 = rets.copy()
    rets2.iloc[107:] *= 10.0          # futur (fenêtre test) modifié
    w2, _ = gated_weights(experts, rets2, [fold], dates, experts["a"].columns, 2,
                          warmup_alloc={e: 1 / 3 for e in E}, shrink=0.3)
    np.testing.assert_allclose(w1.to_numpy(), w2.to_numpy(), rtol=0, atol=1e-12)
    # si un seul expert a un Sharpe positif, le gate lui est largement attribué
    r2 = rets.copy()
    r2["b"] = -0.01
    r2["c"] = -0.01
    g2 = learn_fold_gates(r2, fold, 2, shrink=0.3)
    assert g2[0, 0] > 0.6 and g2[1, 0] > 0.6


def test_overlay_causal_caps_and_identity():
    """Overlay : causal, |w_i| ≤ max_weight, gross ≤ k_max, identité si tout est neutre."""
    rng = np.random.default_rng(5)
    n, k = 120, 6
    dates = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    cols = [f"S{i}" for i in range(k)]
    closes = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (n, k)), axis=0), index=dates, columns=cols)
    w = pd.DataFrame(rng.normal(0, 0.1, (n, k)), index=dates, columns=cols)
    w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    w_out, diag = risk_overlay(w, closes, None, BASE_COST, target_vol=0.25, vol_window=20,
                               vol_min_periods=10, dd_soft=0.05, dd_hard=0.12, dd_floor=0.25,
                               max_weight=0.3, smooth_alpha=0.5, start_idx=20)
    assert (w_out.iloc[:20].abs().sum().sum() == 0.0)
    assert w_out.abs().max().max() <= 0.3 + 1e-12
    assert w_out.abs().sum(axis=1).max() <= diag["max_k"] + 1e-9
    assert 0 < diag["mean_k"] <= 1.0
    # causalité : changer les prix futurs ne modifie pas les poids passés
    closes2 = closes.copy()
    closes2.iloc[70:] *= 1.5
    w2, _ = risk_overlay(w, closes2, None, BASE_COST, target_vol=0.25, vol_window=20,
                         vol_min_periods=10, dd_soft=0.05, dd_hard=0.12, dd_floor=0.25,
                         max_weight=0.3, smooth_alpha=0.5, start_idx=20)
    np.testing.assert_allclose(w_out.iloc[:70].to_numpy(), w2.iloc[:70].to_numpy(), rtol=0, atol=1e-12)
    # identité : cible constante, pas de cap/dd/smooth, vol cible énorme → k = k_max = 1
    w_const = w.copy()
    w_id, _ = risk_overlay(w_const, closes, None, BASE_COST, target_vol=10.0, vol_window=20,
                           vol_min_periods=10, k_max=1.0, start_idx=20)
    np.testing.assert_allclose(w_id.iloc[20:].to_numpy(), w_const.iloc[20:].to_numpy(), rtol=0, atol=1e-12)


def test_expert_returns_match_engine():
    """expert_returns ≡ run_panel_backtest (mêmes frais, même funding, même convention)."""
    rng = np.random.default_rng(7)
    n, k = 80, 5
    dates = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
    cols = [f"S{i}" for i in range(k)]
    closes = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (n, k)), axis=0), index=dates, columns=cols)
    w = pd.DataFrame(rng.normal(0, 0.1, (n, k)), index=dates, columns=cols)
    funding = pd.DataFrame(rng.normal(0, 0.0005, (n, k)), index=dates, columns=cols)
    r1 = expert_returns(w, closes, funding, BASE_COST)
    res = run_panel_backtest(w, closes, BASE_COST, funding_daily=funding)
    np.testing.assert_allclose(r1.to_numpy(), res["returns"].to_numpy(), rtol=0, atol=1e-14)


def test_static_weights_and_carry_lag():
    """Combinaison statique : somme des allocations ; carry lag 1 n'utilise pas funding_t."""
    synth = prepare(_synthetic_panel())
    closes, funding, elig = synth["close"], synth["funding"], synth["elig"]
    w_c = carry_weights(funding, elig, lag=1)
    f2 = funding.copy()
    f2.iloc[-1] = f2.iloc[-1] + 10.0       # funding du dernier jour modifié
    w_c2 = carry_weights(f2, elig, lag=1)
    np.testing.assert_allclose(w_c.to_numpy(), w_c2.to_numpy(), rtol=0, atol=1e-12)
    ex = {"momentum": closes.notna().astype(float) / 5.0, "carry": w_c}
    ws = static_weights(ex, {"momentum": 0.6, "carry": 0.4})
    np.testing.assert_allclose(ws.to_numpy(), (0.6 * ex["momentum"] + 0.4 * w_c).to_numpy())


def test_trials_chain_valid_if_present():
    from socle.registry.trials import count_trials, verify_chain
    if TRIALS.exists():
        assert verify_chain(TRIALS)
        assert count_trials(TRIALS) >= 1
    else:
        pytest.skip("trials.jsonl pas encore pré-enregistré")
