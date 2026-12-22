"""Fabriques de donnees synthetiques pour les tests A2 (aucune donnee reelle)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_frames(n: int = 24, k: int = 6, seed: int = 0):
    """Matrices date x symbole : closes croissants, funding en eventail + bruit doux.

    S0 a le funding le plus haut (+0.1 %/j), S(k-1) le plus bas ; la variation
    temporelle (sinusoide) rend le signal non constant d'un jour a l'autre.
    """
    idx = pd.date_range("2024-01-01", periods=int(n), freq="D", tz="UTC")
    syms = [f"S{i}" for i in range(int(k))]
    t = np.arange(int(n), dtype=float)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1e-5, size=(int(n), int(k)))
    closes = pd.DataFrame(
        {s: 100.0 * (1.01 + 0.004 * i) ** t for i, s in enumerate(syms)}, index=idx)
    funding = pd.DataFrame(
        {s: (0.001 - 0.0004 * i) + 0.0001 * np.sin(0.7 * t + i) + noise[:, i]
         for i, s in enumerate(syms)}, index=idx)
    elig = pd.DataFrame(True, index=idx, columns=syms)
    return idx, syms, closes, funding, elig
