"""Tests A3 PPO-PF — environnement de portefeuille (numpy) : récompense nette, turnover, coins."""

from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a3_ppo_pf.src.data import Steps
from approaches.a3_ppo_pf.src.env import PortfolioEnv, episode_returns


def _fake_steps(K=3, S=2):
    X = np.zeros((K, S, 4), dtype=np.float32)
    RF = np.zeros((K, S), dtype=np.float32)
    SP = np.ones((K, S), dtype=np.float32)  # spread 1 bp
    mask = np.ones((K, S), dtype=bool)
    dates = pd.date_range("2020-01-01", periods=K, freq="h").to_numpy()
    return Steps("1h", 1, (1,), np.arange(K), dates, dates, ["A", "B"], X, RF, SP, mask)


def test_episode_returns_hand():
    st = _fake_steps(K=3, S=2)
    st.RF[0] = [0.01, 0.0]
    w = np.array([[1.0, -1.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    out = episode_returns(w, st, cost_mult=1.0)
    # step 0 : gross = 0.01 ; dw = |w−0| = 2 → coût unitaire 0.5×1 + 0.5 = 1 bp → cost = 2e-4
    assert abs(out["gross"][0] - 0.01) < 1e-7
    assert abs(out["turnover"][0] - 2.0) < 1e-6
    assert abs(out["cost"][0] - 2e-4) < 1e-9
    assert abs(out["returns"][0] - (0.01 - 2e-4)) < 1e-6
    # step 1 : w passe de [1,−1] à 0 → dw = 2, cost 2e-4, gross 0
    assert abs(out["turnover"][1] - 2.0) < 1e-6
    assert abs(out["returns"][1] - (-2e-4)) < 1e-9


def test_stress_doubles_cost():
    st = _fake_steps(K=1, S=2)
    st.RF[0] = [0.01, 0.0]
    w = np.array([[1.0, -1.0]], dtype=np.float32)
    a = episode_returns(w, st, cost_mult=1.0)
    b = episode_returns(w, st, cost_mult=2.0)
    assert abs(b["cost"][0] - 2 * a["cost"][0]) < 1e-12
    assert abs(b["gross"][0] - a["gross"][0]) < 1e-12


def test_mask_zeros_weights():
    st = _fake_steps(K=1, S=2)
    st.RF[0] = [0.01, 0.02]
    st.mask[0, 1] = False
    w = np.array([[1.0, -1.0]], dtype=np.float32)
    out = episode_returns(w, st, 1.0)
    # B masqué → poids effectif 0 → gross = 0.01, turnover = 1
    assert abs(out["gross"][0] - 0.01) < 1e-7
    assert abs(out["turnover"][0] - 1.0) < 1e-6


def test_portfolio_env_rollout():
    st = _fake_steps(K=2, S=2)
    st.RF[0] = [0.01, 0.0]
    st.RF[1] = [0.02, 0.0]
    env = PortfolioEnv(st, cost_mult=1.0)
    _, _, w_prev = env.reset()
    assert (w_prev == 0).all()
    w0 = np.array([1.0, -1.0], dtype=np.float32)
    _, _, done, info = env.step(w0)
    assert not done
    assert abs(info["gross"] - 0.01) < 1e-7
    w1 = np.array([1.0, -1.0], dtype=np.float32)
    _, _, done, info1 = env.step(w1)
    assert done
    assert abs(info1["turnover"]) < 1e-9  # mêmes poids → pas de turnover
    assert abs(info1["gross"] - 0.02) < 1e-7
