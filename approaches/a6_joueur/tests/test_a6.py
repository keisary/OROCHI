"""Tests A6 Le Joueur (donnees, env, modele, PPO, verdict)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from approaches.a6_joueur.src import data as D
from approaches.a6_joueur.src.env import (FoldTensors, PortfolioEnv, rollout_deterministic)
from approaches.a6_joueur.src.model import ActorCritic, scores_to_weights
from approaches.a6_joueur.src.ppo import train_ppo
from approaches.a6_joueur.src.walkforward import verdict_from_metrics


def _toy_fold(T=3, K=2, F=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    feat = torch.randn(T, K, F, generator=g)
    ret = torch.zeros(T, K)
    if K >= 2 and T >= 3:
        ret[0, 0], ret[0, 1] = 0.01, -0.02
        ret[1, 0] = 0.03
        ret[2, 1] = 0.01
    fund = torch.zeros(T, K)
    mask = torch.ones(T, K)
    symidx = torch.arange(K).repeat(T, 1)
    return FoldTensors(features=feat, ret_next=ret, funding=fund, elig=mask,
                       sym_index=symidx, n_symbols=K,
                       dates=[f"2024-01-0{i + 1}" for i in range(T)])


def test_scores_to_weights_neutral_norm_and_mask():
    s = torch.tensor([[1.0, -0.5, 0.3], [0.0, 0.0, 0.0]])
    m = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    w = scores_to_weights(s, m)
    assert float(w[0].abs().sum()) == pytest.approx(1.0, abs=1e-6)
    assert abs(float(w[0].sum())) < 1e-6
    assert float(w[0, 2]) == 0.0
    assert torch.allclose(w[1], torch.zeros(3))


def test_env_accounting_matches_engine_convention():
    fold = _toy_fold()
    env = PortfolioEnv(fold, cost_bps=6.0, risk_aversion=0.0)
    env.reset()
    w = torch.tensor([0.5, -0.5])
    (_x, _m, _wp), reward, done, info = env.step(w)
    assert float(info["gross"]) == pytest.approx(0.5 * 0.01 + 0.5 * 0.02, abs=1e-7)
    assert float(info["turnover"]) == pytest.approx(1.0, abs=1e-6)
    assert float(info["fee"]) == pytest.approx(6e-4, abs=1e-9)
    assert float(info["r_net"]) == pytest.approx(0.015 - 6e-4, abs=1e-9)
    assert float(reward) == pytest.approx(float(info["r_net"]), abs=1e-9)
    # meme poids au pas suivant -> turnover nul, funding nul
    (_x, _m, _wp), reward2, _d2, info2 = env.step(w)
    assert float(info2["turnover"]) == pytest.approx(0.0, abs=1e-6)


def test_env_funding_charged_to_long_and_risk_aversion():
    fold = _toy_fold()
    fold.funding[0] = torch.tensor([0.001, 0.0])
    env = PortfolioEnv(fold, cost_bps=0.0, risk_aversion=1.0)
    env.reset()
    (_x, _m, _wp), reward, _d, info = env.step(torch.tensor([0.5, -0.5]))
    r_net = 0.015 - 0.5 * 0.001
    assert float(info["r_net"]) == pytest.approx(r_net, abs=1e-9)
    assert float(reward) == pytest.approx(r_net - r_net * r_net, abs=1e-9)


def test_train_ppo_smoke_shape():
    fold = _toy_fold(T=40, K=3)
    actor, hist = train_ppo(fold, seed=0, device="cpu", iterations=2)
    assert len(hist) == 2 and "p_loss" in hist[0]
    x, m, wp = PortfolioEnv(fold).reset()
    w = actor.act(x, wp, m)
    assert w.shape == (3,)
    assert float(w.abs().sum()) <= 1.0 + 1e-5


def test_rollout_deterministic_shapes():
    fold = _toy_fold(T=3, K=2)
    actor = ActorCritic(n_features=9)
    ws, rews, rnets, turns, si = rollout_deterministic(actor, fold)
    assert ws.shape == (3, 2) and rews.shape == (3,) and rnets.shape == (3,)
    assert si.shape == (3, 2)


def test_panel_truncated_before_holdout():
    panel = D.load_panel()
    assert pd.Timestamp(panel["ts"].max()) <= D.CUTOFF
    assert pd.Timestamp(panel["ts"].min()) >= pd.Timestamp("2019-01-01", tz="UTC")


def test_features_no_lookahead_on_real_panel():
    panel = D.load_panel()
    dates = np.sort(panel["ts"].unique())
    d = dates[len(dates) - 20]
    sub = panel[panel["ts"] <= d].reset_index(drop=True)
    ds_full = D.build_dataset(panel)
    ds_sub = D.build_dataset(sub)
    i_full = int(ds_full.dates.get_loc(pd.Timestamp(d)))
    i_sub = int(ds_sub.dates.get_loc(pd.Timestamp(d)))
    common = [s for s in ds_sub.symbols if s in ds_full.symbols]
    idx_f = [ds_full.symbols.index(s) for s in common]
    idx_s = [ds_sub.symbols.index(s) for s in common]
    a = ds_full.features[i_full][idx_f]
    b = ds_sub.features[i_sub][idx_s]
    assert np.allclose(a, b, atol=1e-5)


def test_verdict_thresholds_logic():
    good = {"sharpe_oos": 1.0, "t": 2.5, "dsr": 0.97, "max_dd": 0.2, "sharpe_x2": 0.9}
    v, c = verdict_from_metrics(good, 3)
    assert v == "GO" and all(c.values())
    bad = dict(good, max_dd=0.3)
    v2, c2 = verdict_from_metrics(bad, 3)
    assert v2 == "NO-GO" and c2["max_dd<0.25"] is False
    bad2 = dict(good, sharpe_oos=0.5)
    assert verdict_from_metrics(bad2, 3)[0] == "NO-GO"
