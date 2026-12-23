"""Tests du GCN maison et du contrôle MLP (shapes, formule, usage du graphe)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from approaches.a7_reseau.src.graph import normalize_adjacency, topk_adjacency
from approaches.a7_reseau.src.model import GCN, MLP, fit_predict, make_model


def _batch(seed: int = 0, B: int = 4, N: int = 50, F: int = 6):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, N, F, generator=g)
    rng = np.random.default_rng(seed)
    adjs = []
    for _ in range(B):
        C = np.corrcoef(rng.normal(size=(60, N)), rowvar=False)
        adjs.append(torch.as_tensor(normalize_adjacency(topk_adjacency(C, 5)), dtype=torch.float32))
    return x, torch.stack(adjs)


def test_forward_shapes_and_matched_param_counts():
    x, a = _batch()
    gcn = GCN(in_dim=6, hidden=32, layers=2).eval()
    mlp = MLP(in_dim=6, hidden=32, layers=2).eval()
    with torch.no_grad():
        out_g = gcn(x, a)
        out_m = mlp(x, a)
    assert out_g.shape == (4, 50)
    assert out_m.shape == (4, 50)
    n_g = sum(p.numel() for p in gcn.parameters())
    n_m = sum(p.numel() for p in mlp.parameters())
    assert n_g == n_m, "contrôle apparié : même nombre de paramètres"
    assert n_g == 6 * 32 + 32 + 32 * 32 + 32 + 32 + 1


def test_gcn_layer_matches_reference_formula():
    """1 couche : H = relu(Â X W + b), score = H w3 + b3."""
    torch.manual_seed(11)
    gcn = GCN(in_dim=3, hidden=4, layers=1).eval()
    x = torch.randn(2, 5, 3)
    C = np.corrcoef(np.random.default_rng(5).normal(size=(50, 5)), rowvar=False)
    Ahat = torch.as_tensor(normalize_adjacency(topk_adjacency(C, 2)), dtype=torch.float32)
    a = Ahat.unsqueeze(0).repeat(2, 1, 1)
    with torch.no_grad():
        out = gcn(x, a)
        lin = gcn.layers[0]
        h = F.relu(lin(torch.matmul(a, x)))
        expected = gcn.head(h).squeeze(-1)
    assert torch.allclose(out, expected, atol=1e-6)


def test_gcn_uses_graph_mlp_does_not():
    x, a = _batch(seed=2)
    # second graphe différent (aléatoire normalisé)
    _, a2 = _batch(seed=99)
    torch.manual_seed(0)
    gcn = GCN(in_dim=6, hidden=16, layers=2).eval()
    torch.manual_seed(0)
    mlp = MLP(in_dim=6, hidden=16, layers=2).eval()
    with torch.no_grad():
        g1 = gcn(x, a)
        g2 = gcn(x, a2)
        m1 = mlp(x, a)
        m2 = mlp(x, a2)
    assert (g1 - g2).abs().max() > 1e-5, "le GCN doit dépendre de l'adjacence"
    assert torch.allclose(m1, m2), "le MLP ne doit pas dépendre de l'adjacence"


def test_gcn_padding_is_inert():
    """Des nœuds paddés (features nulles, bloc de graphe séparé) n'affectent pas les vrais."""
    torch.manual_seed(3)
    gcn = GCN(in_dim=6, hidden=16, layers=2).eval()
    C = np.corrcoef(np.random.default_rng(4).normal(size=(60, 6)), rowvar=False)
    A6 = normalize_adjacency(topk_adjacency(C, 3)).astype(np.float32)
    x6 = torch.randn(1, 6, 6)
    a6 = torch.as_tensor(A6).unsqueeze(0)
    a10 = torch.zeros(1, 10, 10)
    a10[0, :6, :6] = torch.as_tensor(A6)
    a10[0, 6:, 6:] = torch.eye(4)  # self-loops des nœuds paddés
    x10 = torch.zeros(1, 10, 6)
    x10[0, :6] = x6[0]
    with torch.no_grad():
        o6 = gcn(x6, a6)
        o10 = gcn(x10, a10)
    assert torch.allclose(o6, o10[0, :6], atol=1e-5)
    assert torch.isfinite(o10).all()


def test_fit_predict_smoke_and_determinism():
    rng = np.random.default_rng(7)
    T, N, F = 24, 6, 6
    x = rng.normal(size=(T, N, F)).astype(np.float32)
    C = np.zeros((T, N, N), dtype=np.float32)
    for i in range(T):
        C[i] = rng.normal(size=(N, N))
        C[i] = 0.5 * (C[i] + C[i].T)
    a = torch.as_tensor(np.stack([normalize_adjacency(topk_adjacency(C[i], 2)) for i in range(T)]),
                        dtype=torch.float32)
    m = torch.ones(T, N)
    y = torch.as_tensor(rng.normal(size=(T, N)).astype(np.float32))
    xt = torch.as_tensor(x)
    p1 = fit_predict("gcn", xt[:16], a[:16], m[:16], y[:16], xt[16:], a[16:],
                     hidden=8, layers=2, epochs=2, batch_size=8, seed=1, device="cpu")
    p2 = fit_predict("gcn", xt[:16], a[:16], m[:16], y[:16], xt[16:], a[16:],
                     hidden=8, layers=2, epochs=2, batch_size=8, seed=1, device="cpu")
    pm = fit_predict("mlp", xt[:16], a[:16], m[:16], y[:16], xt[16:], a[16:],
                     hidden=8, layers=2, epochs=2, batch_size=8, seed=1, device="cpu")
    assert p1.shape == (8, N) and pm.shape == (8, N)
    assert np.isfinite(p1).all() and np.isfinite(pm).all()
    assert np.allclose(p1, p2), "même seed -> mêmes prédictions"
    assert make_model("gcn", 6, 8, 2).__class__ is GCN
    assert make_model("mlp", 6, 8, 2).__class__ is MLP
