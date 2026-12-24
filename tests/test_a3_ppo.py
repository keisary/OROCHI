"""Tests A3 PPO-PF — PPO : rollout, GAE/update, déterminisme (torch requis ; skip sinon)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from approaches.a3_ppo_pf.src.data import Steps  # noqa: E402
from approaches.a3_ppo_pf.src.model import ActorCritic  # noqa: E402
from approaches.a3_ppo_pf.src.ppo import rollout, train_ppo  # noqa: E402

CFG = dict(
    hidden=8,
    layers=1,
    iterations=2,
    gamma=0.99,
    gae_lambda=0.95,
    clip=0.2,
    lr=1e-3,
    ppo_epochs=2,
    vf_coef=0.5,
    ent_coef=0.0,
    reward_scale=100.0,
    init_log_std=-1.0,
    init_alpha=2.0,
    seed=0,
)


def _fake_steps(K=24, S=5, F=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(K, S, F)).astype(np.float32)
    RF = rng.normal(0, 0.01, size=(K, S)).astype(np.float32)
    SP = np.ones((K, S), dtype=np.float32)
    mask = np.ones((K, S), dtype=bool)
    mask[:, -1] = False
    dates = pd.date_range("2020-01-01", periods=K, freq="h").to_numpy()
    return Steps("1h", 1, (1,), np.arange(K), dates, dates, [f"S{i}" for i in range(S)], X, RF, SP, mask)


def test_rollout_shapes():
    st = _fake_steps()
    ac = ActorCritic(6, hidden=8)
    gen = torch.Generator().manual_seed(0)
    ro = rollout(ac, st, gen=gen, stochastic=True)
    assert ro["x"].shape == (24, 5, 6)
    assert ro["r"].shape == (24,)
    assert ro["w"].shape == (24, 5)
    assert torch.isfinite(ro["r"]).all()
    # poids nuls sur l'instrument masqué
    assert (ro["w"][:, -1] == 0).all()


def test_rollout_deterministic():
    st = _fake_steps()
    ac = ActorCritic(6, hidden=8)
    a = rollout(ac, st, stochastic=False)
    b = rollout(ac, st, stochastic=False)
    assert torch.allclose(a["w"], b["w"])


def test_train_ppo_runs_and_finite():
    st = _fake_steps()
    ac, hist = train_ppo(st, CFG, seed=0)
    assert isinstance(ac, ActorCritic)
    assert len(hist) == 2
    assert all(np.isfinite(h["mean_r_net"]) for h in hist)
    assert all(np.isfinite(h["p_loss"]) for h in hist)


def test_train_ppo_deterministic():
    st = _fake_steps()
    _, h1 = train_ppo(st, CFG, seed=3)
    _, h2 = train_ppo(st, CFG, seed=3)
    assert [h["mean_r_net"] for h in h1] == [h["mean_r_net"] for h in h2]
