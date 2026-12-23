"""Graphe dynamique A7 : corrélations roulantes -> top-k par nœud -> normalisation GCN."""
from __future__ import annotations

import numpy as np
import pandas as pd


def topk_adjacency(corr: np.ndarray, k: int) -> np.ndarray:
    """Adjacence non orientée, symétrique et sans diagonale.

    Pour chaque nœud on garde ses ``k`` plus fortes corrélations positives, puis on
    symétrise (moyenne des deux directions). Les corrélations négatives sont ignorées.
    """
    C = np.asarray(corr, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("corr must be a square matrix")
    n = C.shape[0]
    A = np.zeros((n, n), dtype=float)
    if n <= 1 or int(k) <= 0:
        return A
    W = np.maximum(C, 0.0)
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    kk = min(int(k), n - 1)
    idx = np.argpartition(-W, kk - 1, axis=1)[:, :kk]
    rows = np.arange(n)[:, None]
    sel = np.zeros((n, n), dtype=bool)
    sel[rows, idx] = True
    sel &= W > 0.0
    D = np.where(sel, W, 0.0)
    A = 0.5 * (D + D.T)
    A = np.maximum(A, 0.0)
    np.fill_diagonal(A, 0.0)
    return A


def normalize_adjacency(A: np.ndarray) -> np.ndarray:
    """Normalisation GCN : Â = D^{-1/2} (A + I) D^{-1/2}."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix")
    n = A.shape[0]
    if n == 0:
        return A.copy()
    A_hat = A + np.eye(n)
    deg = A_hat.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    return inv_sqrt[:, None] * A_hat * inv_sqrt[None, :]


def adjacency_from_returns(returns_window: np.ndarray, k: int,
                           min_periods: int = 10) -> np.ndarray:
    """Fenêtre de rendements (L x n) -> corrélations -> top-k -> Â (self-loops inclus)."""
    R = np.asarray(returns_window, dtype=float)
    if R.ndim != 2 or R.shape[1] == 0:
        return np.zeros((0, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = pd.DataFrame(R).corr(min_periods=min_periods).to_numpy(dtype=float)
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    return normalize_adjacency(topk_adjacency(C, k))


def adjacency_tensor(C: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """Empile les opérateurs Â (T,N,N) à partir des matrices de corrélation par date."""
    C = np.asarray(C)
    T, N, _ = C.shape
    out = np.zeros((T, N, N), dtype=np.float32)
    for i in range(T):
        n = int(np.asarray(mask[i]).sum())
        if n == 0:
            continue
        A = topk_adjacency(C[i, :n, :n].astype(float), k)
        out[i, :n, :n] = normalize_adjacency(A).astype(np.float32)
    return out
