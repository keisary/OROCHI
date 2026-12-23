"""Tests modele, poids et perte Sharpe differentiable A3."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from approaches.a3_trend.src.loss import dv_sharpe_loss
from approaches.a3_trend.src.model import (
    DeepMomentumNet, scatter_scores, scores_to_weights, scores_to_weights_np,
)


def test_scores_to_weights_neutral_and_normalized():
    torch.manual_seed(0)
    T, S = 6, 10
    scores = torch.randn(T, S)
    elig = torch.rand(T, S) > 0.3
    elig[:, 0] = True
    w = scores_to_weights(scores, elig)
    assert w.shape == (T, S)
    assert torch.allclose(w.abs().sum(dim=1), torch.ones(T), atol=1e-6)
    assert torch.allclose(w.sum(dim=1), torch.zeros(T), atol=1e-6)
    assert (w[~elig].abs() < 1e-12).all()
    # aucun eligible -> poids nuls
    w0 = scores_to_weights(scores, torch.zeros(T, S, dtype=torch.bool))
    assert (w0 == 0).all()


def test_scores_to_weights_torch_matches_numpy():
    rng = np.random.default_rng(3)
    scores = rng.normal(size=(8, 7))
    elig = rng.random((8, 7)) > 0.25
    elig[:, 0] = True
    w_t = scores_to_weights(torch.tensor(scores, dtype=torch.float64),
                            torch.tensor(elig)).numpy()
    w_n = scores_to_weights_np(scores, elig)
    np.testing.assert_allclose(w_t, w_n, atol=1e-10)


def test_model_output_shape_and_gradient():
    torch.manual_seed(0)
    model = DeepMomentumNet(n_features=5, hidden=16, dropout=0.0)
    x = torch.randn(12, 60, 5, requires_grad=True)
    out = model(x)
    assert out.shape == (12,)
    assert torch.isfinite(out).all()
    out.sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0.0


def test_scatter_and_loss_match_numpy_reference():
    rng = np.random.default_rng(7)
    T, S = 10, 6
    elig = rng.random((T, S)) > 0.2
    elig[:, 0] = True
    scores = torch.tensor(rng.normal(size=(T, S)), dtype=torch.float64, requires_grad=True)
    fwd = torch.tensor(rng.normal(0.0005, 0.02, size=(T, S)), dtype=torch.float64)
    fund = torch.tensor(rng.normal(0.0001, 0.0005, size=(T, S)), dtype=torch.float64)
    cost_rate, lam, periods = 0.0006, 0.0005, 365

    loss, info = dv_sharpe_loss(scores, torch.tensor(elig), fwd, fund,
                                cost_rate=cost_rate, turnover_penalty=lam, periods=periods)
    loss.backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()
    assert float(scores.grad.abs().sum()) > 0.0

    # reference numpy
    w = scores_to_weights_np(scores.detach().numpy(), elig)
    prev = np.vstack([np.zeros((1, S)), w[:-1]])
    turn = np.abs(w - prev).sum(axis=1)
    net = (w * fwd.numpy()).sum(axis=1) - cost_rate * turn - (w * fund.numpy()).sum(axis=1)
    sharpe = net.mean() / net.std(ddof=0) * math.sqrt(periods)
    ref = -sharpe + lam * turn.mean()
    assert float(loss.detach()) == pytest.approx(float(ref), abs=1e-5)
    assert float(info["turnover"]) == pytest.approx(float(turn.mean()), abs=1e-9)


def test_scatter_scores_places_values():
    scores = torch.arange(4, dtype=torch.float32, requires_grad=True)
    t_idx = torch.tensor([0, 0, 1, 2])
    s_idx = torch.tensor([1, 3, 0, 2])
    m = scatter_scores(scores, t_idx, s_idx, 3, 4)
    assert m.shape == (3, 4)
    assert float(m[0, 1]) == 0.0 and float(m[0, 3]) == 1.0
    assert float(m[1, 0]) == 2.0 and float(m[2, 2]) == 3.0
    assert float(m.sum()) == 6.0
    m.sum().backward()
    assert torch.allclose(scores.grad, torch.ones(4))
