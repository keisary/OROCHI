"""Tests A2 CGAT — couche GAT, modèle, entraînement (torch requis ; skip sinon)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from approaches.a2_cgat.src.graph import build_graph  # noqa: E402
from approaches.a2_cgat.src.model import CGAT, GATLayer  # noqa: E402
from approaches.a2_cgat.src.train import (  # noqa: E402
    build_model,
    compute_loss,
    masked_ce,
    masked_mse,
    predict,
    train_model,
)


def test_gatlayer_masked_attention_blocks_non_neighbours():
    torch.manual_seed(0)
    layer = GATLayer(4, 4, heads=2, dropout=0.0)
    layer.eval()
    adj = torch.zeros(5, 5, dtype=torch.bool)
    adj[0, 1] = adj[1, 0] = True
    adj[0, 0] = adj[1, 1] = True
    adj[2, 3] = adj[3, 2] = True
    adj[2, 2] = adj[3, 3] = True
    adj[4, 4] = True
    h = torch.randn(1, 5, 4)
    y = layer(h, adj)
    h2 = h.clone()
    h2[0, 2] += 10.0
    y2 = layer(h2, adj)
    assert torch.allclose(y[:, :2], y2[:, :2], atol=1e-6)
    assert not torch.allclose(y[:, 2:4], y2[:, 2:4])
    h3 = h.clone()
    h3[0, 1] += 10.0
    y3 = layer(h3, adj)
    assert not torch.allclose(y[:, 0], y3[:, 0])


def test_cgat_output_shapes():
    g = build_graph(["EURUSD", "USDJPY", "XAUUSD"])
    adj = torch.from_numpy(g["adj"])
    m = CGAT(6, 3, 7, (1, 4), d=8, heads=2, layers=2, dropout=0.0)
    out = m(torch.randn(2, 3, 6), adj)
    assert out["l1"].shape == (2, 3, 2)
    assert out["l3"].shape == (2, 3, 2, 3)
    assert out["l5"].shape == (2, 3, 2)


def test_masked_mse_ce():
    p = torch.tensor([1.0, 2.0, 3.0])
    t = torch.tensor([1.0, float("nan"), 5.0])
    assert torch.isclose(masked_mse(p, t), torch.tensor(2.0))
    logits = torch.zeros(4, 3)
    target = torch.tensor([-1, 2, -1, 0])
    assert torch.isclose(masked_ce(logits, target), torch.tensor(float(np.log(3.0))))


def test_compute_loss_backprop():
    g = build_graph(["EURUSD", "USDJPY", "XAUUSD"])
    adj = torch.from_numpy(g["adj"])
    m = CGAT(6, 3, 7, (1, 4), d=8, heads=2, layers=1, dropout=0.0)
    x = torch.randn(4, 3, 6)
    y1 = torch.randn(4, 3, 2)
    y3 = torch.randint(0, 3, (4, 3, 2))
    y5 = torch.randn(4, 3, 2)
    loss = compute_loss(m(x, adj), y1, y3, y5)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(gr).all() for gr in grads)


def test_build_model_deterministic():
    g = build_graph(["EURUSD", "USDJPY", "XAUUSD"])
    cfg = {"seed": 3, "d": 8, "heads": 2, "layers": 1, "dropout": 0.0}
    m1 = build_model(6, 3, 7, (1,), cfg)
    m2 = build_model(6, 3, 7, (1,), cfg)
    for a, b in zip(m1.parameters(), m2.parameters(), strict=True):
        assert torch.equal(a, b)
    assert g["n_nodes"] == 7


def test_train_model_runs():
    rng = np.random.default_rng(0)
    g = build_graph(["EURUSD", "USDJPY", "XAUUSD"])
    N, S, F, H = 12, 3, 6, 2
    X = rng.normal(size=(N, S, F)).astype(np.float32)
    y1 = rng.normal(size=(N, S, H)).astype(np.float32)
    y3 = rng.integers(0, 3, size=(N, S, H)).astype(np.int8)
    y5 = rng.normal(size=(N, S, H)).astype(np.float32)
    cfg = {
        "seed": 0,
        "d": 8,
        "heads": 2,
        "layers": 1,
        "dropout": 0.0,
        "lr": 1e-3,
        "batch_dates": 4,
        "max_epochs": 2,
        "patience": 1,
    }
    model, hist = train_model(X, y1, y3, y5, X[:4], y1[:4], y3[:4], y5[:4], g["adj"], (1, 4), cfg)
    assert 1 <= len(hist) <= 2
    out = predict(model, X[:5], g["adj"])
    assert out["l1"].shape == (5, S, H)
    assert out["l3"].shape == (5, S, H, 3)
