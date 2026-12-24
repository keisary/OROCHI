"""Tests A1 MHTN — modèle et entraînement (torch requis ; skip sinon)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from approaches.a1_mhtn.src.model import MHTN, TCNBlock  # noqa: E402
from approaches.a1_mhtn.src.train import (  # noqa: E402
    build_model,
    compute_loss,
    masked_ce,
    masked_mse,
    predict,
    train_model,
)


def test_tcnblock_causal():
    blk = TCNBlock(4, 4, kernel=3, dilation=2, dropout=0.0)
    blk.eval()
    x = torch.randn(2, 4, 12)
    y = blk(x)
    x2 = x.clone()
    x2[:, :, -1] += 5.0
    y2 = blk(x2)
    assert torch.allclose(y[:, :, :-1], y2[:, :, :-1], atol=1e-6)
    assert not torch.allclose(y[:, :, -1], y2[:, :, -1])


def test_mhtn_output_shapes():
    m = MHTN(6, (1, 4), channels=8, dilations=(1, 2), kernel=3, dropout=0.0)
    out = m(torch.randn(3, 10, 6))
    assert out["l1"].shape == (3, 2)
    assert out["l3"].shape == (3, 2, 3)
    assert out["l5"].shape == (3, 2)


def test_masked_mse_ignores_nan():
    p = torch.tensor([1.0, 2.0, 3.0])
    t = torch.tensor([1.0, float("nan"), 5.0])
    exp = (0.0 + (3.0 - 5.0) ** 2) / 2
    assert torch.isclose(masked_mse(p, t), torch.tensor(exp))


def test_masked_ce_ignores_missing():
    logits = torch.zeros(4, 3)
    target = torch.tensor([-1, 2, -1, 0])
    val = masked_ce(logits, target)
    assert torch.isclose(val, torch.tensor(float(np.log(3.0))))


def test_loss_backprop_finite():
    m = MHTN(5, (1, 3), channels=8, dilations=(1, 2), dropout=0.0)
    x = torch.randn(16, 6, 5)
    y1 = torch.randn(16, 2)
    y3 = torch.randint(0, 3, (16, 2))
    y5 = torch.randn(16, 2)
    loss = compute_loss(m(x), y1, y3, y5)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_build_model_deterministic():
    cfg = {"seed": 3, "channels": 8, "dilations": (1, 2), "dropout": 0.0}
    m1 = build_model(4, (1,), cfg)
    m2 = build_model(4, (1,), cfg)
    for a, b in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(a, b)


def test_train_model_runs():
    rng = np.random.default_rng(0)
    N, T, F, H = 128, 6, 4, 2
    X = rng.normal(size=(N, T, F)).astype(np.float32)
    y1 = rng.normal(size=(N, H)).astype(np.float32)
    y3 = rng.integers(0, 3, size=(N, H)).astype(np.int8)
    y5 = rng.normal(size=(N, H)).astype(np.float32)
    cfg = {
        "seed": 0,
        "channels": 8,
        "dilations": (1, 2),
        "dropout": 0.0,
        "lr": 1e-3,
        "batch_size": 32,
        "max_epochs": 2,
        "patience": 1,
    }
    model, hist = train_model(X, y1, y3, y5, X[:32], y1[:32], y3[:32], y5[:32], (1, 4), cfg)
    assert isinstance(model, MHTN)
    assert 1 <= len(hist) <= 2
    assert all(np.isfinite(h["valid"]) for h in hist)
    out = predict(model, X[:10])
    assert out["l1"].shape == (10, H)
    assert out["l3"].shape == (10, H, 3)
    assert all(isinstance(m, nn.Module) for m in model.modules())
