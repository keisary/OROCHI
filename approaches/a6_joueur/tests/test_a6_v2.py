"""Tests A6 deep-dive v2 : features v2, execution (smooth/cap), reward shaping, vol targeting causal."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from approaches.a6_joueur.src import data as D
from approaches.a6_joueur.src.env import FoldTensors, PortfolioEnv, project_cap_slots
from approaches.a6_joueur.src.model import ActorCritic, scores_to_weights
from approaches.a6_joueur.src.ppo import train_ppo
from approaches.a6_joueur.src.pipeline import apply_vol_target, verdict_checks


def _toy_fold(T=4, K=4, F=21, seed=0):
    g = torch.Generator().manual_seed(seed)
    feat = torch.randn(T, K, F, generator=g)
    ret = torch.zeros(T, K)
    vals = torch.tensor([0.01, -0.02, 0.03, -0.01])
    ret[0, :min(K, 4)] = vals[:min(K, 4)]
    fund = torch.zeros(T, K)
    mask = torch.ones(T, K)
    symidx = torch.arange(K).repeat(T, 1)
    return FoldTensors(features=feat, ret_next=ret, funding=fund, elig=mask,
                       sym_index=symidx, n_symbols=K,
                       dates=[f"2024-01-0{i + 1}" for i in range(T)])


def test_features_v2_shapes_and_causality():
    panel = D.load_panel()
    ds_full = D.build_dataset(panel, feature_set="v2")
    assert ds_full.features.shape[2] == D.N_FEATURES_V2 == 21
    assert list(ds_full.feature_names) == list(D.FEATURE_NAMES_V2)
    assert np.isfinite(ds_full.features).all()
    dates = np.sort(panel["ts"].unique())
    d = dates[len(dates) - 15]
    sub = panel[panel["ts"] <= d].reset_index(drop=True)
    ds_sub = D.build_dataset(sub, feature_set="v2")
    i_full = int(ds_full.dates.get_loc(d))
    i_sub = int(ds_sub.dates.get_loc(d))
    common = [s for s in ds_sub.symbols if s in ds_full.symbols]
    idx_f = [ds_full.symbols.index(s) for s in common]
    idx_s = [ds_sub.symbols.index(s) for s in common]
    a = ds_full.features[i_full][idx_f]
    b = ds_sub.features[i_sub][idx_s]
    assert np.allclose(a, b, atol=1e-5)


def test_env_smoothing_reduces_turnover_and_interpolates():
    fold = _toy_fold()
    env = PortfolioEnv(fold, cost_bps=0.0, risk_aversion=0.0, smooth=0.5)
    env.reset()
    target = torch.tensor([0.25, -0.25, 0.25, -0.25])
    (_x, _m, _wp), _r, _d, info = env.step(target)
    # premier pas : w_prev = 0 -> w_exec = 0.5 * cible
    assert torch.allclose(info["w"], 0.5 * target, atol=1e-6)
    assert float(info["turnover"]) == pytest.approx(0.5, abs=1e-6)
    (_x, _m, _wp), _r, _d, info2 = env.step(target)
    assert torch.allclose(info2["w"], 0.75 * target, atol=1e-6)  # converge vers la cible
    env1 = PortfolioEnv(fold, cost_bps=0.0, risk_aversion=0.0, smooth=1.0)
    env1.reset()
    _o, _r, _d, i1 = env1.step(target)
    assert float(i1["turnover"]) > float(info["turnover"])


def test_env_cap_enforces_concentration_limit():
    fold = _toy_fold(T=3, K=10)
    env = PortfolioEnv(fold, cost_bps=0.0, risk_aversion=0.0, cap=0.15)
    env.reset()
    target = torch.tensor([0.2] * 5 + [-0.2] * 5)
    _o, _r, _d, info = env.step(target)
    w = info["w"]
    assert float(w.abs().max()) <= 0.15 + 1e-4
    assert abs(float(w.sum())) < 1e-4
    assert float(w.abs().sum()) == pytest.approx(1.0, abs=1e-3)


def test_project_cap_slots_matches_weights_constraints():
    w = torch.tensor([0.2, 0.2, 0.1, -0.2, -0.2, -0.1, 0.0, 0.0, 0.0, 0.0])
    m = torch.ones(10)
    out = project_cap_slots(w, m, 0.18)
    assert float(out.abs().max()) <= 0.18 + 1e-5
    assert abs(float(out.sum())) < 1e-5
    assert float(out.abs().sum()) == pytest.approx(1.0, abs=1e-4)


def test_env_reward_shaping_dd_and_hhi():
    fold = _toy_fold(T=3, K=4)
    base = PortfolioEnv(fold, cost_bps=0.0, risk_aversion=0.0, var_scale=1.0)
    base.reset()
    w = torch.tensor([0.3, -0.3, 0.2, -0.2])
    _o, r0, _d, _i = base.step(w)
    pen = PortfolioEnv(fold, cost_bps=0.0, risk_aversion=0.0, hhi_penalty=0.01)
    pen.reset()
    _o, r1, _d, _i = pen.step(w)
    assert float(r1) < float(r0)
    assert float(r0 - r1) == pytest.approx(0.01 * float((w * w).sum()), abs=1e-9)
    dd = PortfolioEnv(fold, cost_bps=0.0, risk_aversion=0.0, dd_penalty=1e-3)
    dd.reset()
    _o, r2, _d, _i = dd.step(torch.tensor([-0.25, 0.25, -0.25, 0.25]))  # perte -> dd > 0
    assert float(r2) < 0.0
    var = PortfolioEnv(fold, cost_bps=0.0, risk_aversion=1.0, var_scale=5.0)
    var.reset()
    _o, r3, _d, _i = var.step(torch.tensor([-0.25, 0.25, -0.25, 0.25]))
    assert float(r3) < 0.0


def test_vol_target_is_causal():
    rng = np.random.default_rng(0)
    T, N = 80, 6
    w = rng.normal(size=(T, N))
    w = w / np.abs(w).sum(axis=1, keepdims=True)
    ret = rng.normal(0, 0.02, size=(T, N))
    fund = np.zeros((T, N))
    warm = rng.normal(0, 0.01, size=50)
    w1, lev1 = apply_vol_target(w, ret, fund, warm, target=0.10, lookback=30)
    ret2 = ret.copy()
    ret2[40:] = rng.normal(0, 0.10, size=(T - 40, N))  # perturbe le futur a partir de t=40
    w2, lev2 = apply_vol_target(w, ret2, fund, warm, target=0.10, lookback=30)
    # le levier jusqu'a t=40 (inclus) ne depend que des rendements < 40
    assert np.allclose(lev1[:41], lev2[:41])
    assert not np.allclose(lev1[45:], lev2[45:])
    # et le levier est bien applique
    assert np.allclose(w1[60], lev1[60] * w[60])


def test_seed_reproducibility_and_difference():
    fold = _toy_fold(T=30, K=3, F=21)
    a1, _ = train_ppo(fold, seed=7, device="cpu", iterations=2, n_features=21)
    a2, _ = train_ppo(fold, seed=7, device="cpu", iterations=2, n_features=21)
    a3, _ = train_ppo(fold, seed=8, device="cpu", iterations=2, n_features=21)
    env = PortfolioEnv(fold)
    x, m, wp = env.reset()
    w1, w2, w3 = a1.act(x, wp, m), a2.act(x, wp, m), a3.act(x, wp, m)
    assert torch.allclose(w1, w2, atol=1e-7)
    assert not torch.allclose(w1, w3, atol=1e-7)


def test_verdict_checks_full_criteria():
    good = {
        "sharpe_oos": 1.2, "t": 2.6, "dsr": 0.97, "max_dd": 0.2, "sharpe_x2": 0.9,
        "turnover": 0.1,
        "subperiods": {"a": {"sharpe": 1.0}, "b": {"sharpe": -0.2}, "c": {"sharpe": 0.5}},
    }
    v, c = verdict_checks(good)
    assert v == "GO" and all(c.values())
    bad = dict(good, turnover=1.2)
    assert verdict_checks(bad)[0] == "NO-GO"
    bad2 = dict(good, subperiods={"a": {"sharpe": 1.0}, "b": {"sharpe": -0.2}, "c": {"sharpe": -0.5}})
    assert verdict_checks(bad2)[0] == "NO-GO"
    bad3 = dict(good, sharpe_x2=0.5)
    assert verdict_checks(bad3)[0] == "NO-GO"
