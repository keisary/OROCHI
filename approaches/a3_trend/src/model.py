"""Modele A3 — Deep Momentum Network (LSTM 1 couche -> tete lineaire -> score).

Le score par (date, symbole) est transforme en poids long-short market-neutral :
    u = tanh(score), centre transversalement sur l'univers eligible, normalise |w|_1 = 1.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .features import FEATURE_NAMES


class DeepMomentumNet(nn.Module):
    def __init__(self, n_features: int = len(FEATURE_NAMES), hidden: int = 32,
                 dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (M, L, F) -> scores (M,)."""
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        return self.head(self.drop(h)).squeeze(-1)


def scores_to_weights(scores: torch.Tensor, elig: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scores (T, S) + masque eligible (T, S) -> poids (T, S).

    - tanh(score) pour borner ;
    - centre sur la moyenne des eligibles (dollar-neutre) ;
    - rezero les non-eligibles ;
    - normalise |w|_1 = 1 par date (0 si aucun eligible).
    """
    m = elig.to(scores.dtype)
    u = torch.tanh(scores) * m
    cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    u = (u - u.sum(dim=1, keepdim=True) / cnt) * m
    den = u.abs().sum(dim=1, keepdim=True) + eps
    return u / den


def scores_to_weights_np(scores: np.ndarray, elig: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Version numpy pure de reference (utilisee dans les tests)."""
    s = np.asarray(scores, dtype=np.float64)
    m = np.asarray(elig, dtype=np.float64)
    u = np.tanh(s) * m
    cnt = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
    u = (u - u.sum(axis=1, keepdims=True) / cnt) * m
    den = np.abs(u).sum(axis=1, keepdims=True) + eps
    return u / den


def scatter_scores(scores: torch.Tensor, t_idx: torch.Tensor, s_idx: torch.Tensor,
                   T: int, S: int) -> torch.Tensor:
    """Scatter des scores (M,) dans une matrice (T, S) (differentiable)."""
    idx = t_idx * S + s_idx
    out = scores.new_zeros(T * S)
    out = out.index_put((idx,), scores, accumulate=False)
    return out.view(T, S)
