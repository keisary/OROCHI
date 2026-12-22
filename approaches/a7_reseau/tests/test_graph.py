"""Tests du graphe dynamique : adjacence top-k, symétrie, normalisation."""
from __future__ import annotations

import numpy as np

from approaches.a7_reseau.src.graph import (
    adjacency_from_returns, adjacency_tensor, normalize_adjacency, topk_adjacency,
)


def _random_corr(n: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, n))
    C = np.corrcoef(X, rowvar=False)
    return np.asarray(C, dtype=float)


def test_topk_adjacency_symmetric_zero_diagonal():
    C = _random_corr(12, seed=1)
    A = topk_adjacency(C, k=5)
    assert A.shape == (12, 12)
    assert np.allclose(A, A.T), "l'adjacence doit être symétrique"
    assert np.allclose(np.diag(A), 0.0), "pas d'auto-boucle dans A (ajoutée à la normalisation)"
    assert (A >= 0).all(), "corrélations négatives ignorées -> poids >= 0"
    # chaque arête appartient au top-k d'au moins un de ses deux endpoints
    W = np.maximum(C, 0.0)
    np.fill_diagonal(W, 0.0)
    kk = 5
    top = np.zeros((12, 12), dtype=bool)
    for i in range(12):
        order = np.argsort(-W[i])[:kk]
        top[i, order] = True
    support = A > 0
    assert not np.any(support & ~(top | top.T))
    # chaque nœud a au moins min(k, #voisins positifs) voisins
    assert (support.sum(axis=1) >= np.minimum(kk, (W > 0).sum(axis=1))).all()


def test_topk_adjacency_ignores_negative_and_diagonal():
    C = np.full((5, 5), -0.5)
    np.fill_diagonal(C, 1.0)
    A = topk_adjacency(C, k=3)
    assert np.allclose(A, 0.0)
    # n=1 ou k=0 -> matrice nulle
    assert np.allclose(topk_adjacency(np.array([[1.0]]), 2), 0.0)
    assert np.allclose(topk_adjacency(_random_corr(6), k=0), 0.0)


def test_normalize_adjacency_formula_and_self_loops():
    C = _random_corr(9, seed=2)
    A = topk_adjacency(C, k=3)
    Ahat = normalize_adjacency(A)
    n = A.shape[0]
    A_self = A + np.eye(n)
    d = A_self.sum(axis=1)
    inv = 1.0 / np.sqrt(d)
    expected = inv[:, None] * A_self * inv[None, :]
    assert np.allclose(Ahat, expected)
    assert np.allclose(Ahat, Ahat.T)
    assert (np.diag(Ahat) > 0).all(), "self-loops présents"
    # nœud isolé : Â_ii = 1
    A_iso = np.zeros((3, 3))
    A_iso[0, 1] = A_iso[1, 0] = 0.5
    Ah = normalize_adjacency(A_iso)
    assert np.isclose(Ah[2, 2], 1.0)
    assert np.allclose(Ah[2, :2], 0.0)


def test_adjacency_from_returns_and_tensor_shapes():
    rng = np.random.default_rng(3)
    R = rng.normal(size=(30, 8))
    Ahat = adjacency_from_returns(R, k=4, min_periods=10)
    assert Ahat.shape == (8, 8)
    assert np.allclose(Ahat, Ahat.T)
    assert np.isfinite(Ahat).all()
    assert (np.diag(Ahat) > 0).all()

    C = np.zeros((4, 50, 50), dtype=np.float32)
    mask = np.zeros((4, 50), dtype=bool)
    for i, n in enumerate([10, 50, 1, 0]):
        mask[i, :n] = True
        if n:
            C[i, :n, :n] = _random_corr(n, seed=10 + i)
    T = adjacency_tensor(C, mask, k=5)
    assert T.shape == (4, 50, 50)
    assert np.isfinite(T).all()
    assert np.allclose(T[0, :10, :10], T[0, :10, :10].T)
    assert np.allclose(T[0, 10:, :], 0.0)
    assert np.isclose(T[2, 0, 0], 1.0), "nœud unique -> self-loop = 1"
    assert np.allclose(T[3], 0.0), "date vide -> opérateur nul"
