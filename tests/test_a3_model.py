"""Tests A3 PPO-PF — acteur-critique et poids (torch requis ; skip sinon)."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from approaches.a3_ppo_pf.src.model import ActorCritic, gaussian_logp, scores_to_weights  # noqa: E402


def test_scores_to_weights_properties():
    torch.manual_seed(0)
    z = torch.randn(2, 5)
    mask = torch.ones(2, 5)
    mask[1, 3:] = 0.0
    w = scores_to_weights(z, mask)
    assert torch.allclose(w.sum(dim=-1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(w.abs().sum(dim=-1), torch.ones(2), atol=1e-5)
    assert (w[1, 3:] == 0).all()


def test_scores_to_weights_zero_mask():
    z = torch.randn(1, 4)
    w = scores_to_weights(z, torch.zeros(1, 4))
    assert (w == 0).all()


def test_gaussian_logp_manual():
    z = torch.tensor([0.0, 0.0])
    mean = torch.tensor([0.0, 0.0])
    log_std = torch.tensor(math.log(2.0))
    mask = torch.tensor([1.0, 1.0])
    lp = gaussian_logp(z, mean, log_std, mask)
    exp = 2 * (-0.5 * math.log(2.0 * math.pi) - math.log(2.0))
    assert abs(float(lp) - exp) < 1e-6
    # masque : un seul instrument actif
    lp1 = gaussian_logp(z, mean, log_std, torch.tensor([1.0, 0.0]))
    assert abs(float(lp1) - exp / 2) < 1e-6


def test_actor_critic_shapes():
    torch.manual_seed(0)
    ac = ActorCritic(6, hidden=8, n_layers=1)
    x = torch.randn(4, 6)  # S=4 instruments, F=6
    w_prev = torch.zeros(4)
    m = torch.ones(4)
    s = ac.scores(x, w_prev)
    assert s.shape == (4,)
    v = ac.value(x, m)
    assert v.shape == ()
    s2, v2 = ac.scores_value(x, w_prev, m)
    assert torch.allclose(s, s2) and torch.allclose(v, v2)
    w = ac.act(x, w_prev, m)
    assert w.shape == (4,)
    assert torch.allclose(w.sum(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(w.abs().sum(), torch.tensor(1.0), atol=1e-5)


def test_actor_critic_value_mask_invariance():
    torch.manual_seed(0)
    ac = ActorCritic(6, hidden=8)
    x = torch.randn(4, 6)
    m = torch.tensor([1.0, 1.0, 0.0, 0.0])
    x2 = x.clone()
    x2[2:] = torch.randn(2, 6) * 100.0  # bruit sur les instruments masqués
    assert torch.allclose(ac.value(x, m), ac.value(x2, m), atol=1e-6)


def test_seed_determinism():
    torch.manual_seed(0)
    a = ActorCritic(6, hidden=8)
    torch.manual_seed(0)
    b = ActorCritic(6, hidden=8)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)
