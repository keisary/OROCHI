"""Controles : poids aleatoires long/short et permutation des rendements."""
from __future__ import annotations

import numpy as np
import pandas as pd


def random_weights(index, symbols, n_long: int = 5, n_short: int = 5, seed: int = 0) -> pd.DataFrame:
    """Poids long/short aleatoires (re-tires chaque date), dollar-neutres (gross 1)."""
    symbols = list(symbols)
    n = len(symbols)
    if n == 0:
        return pd.DataFrame(index=index)
    nl = int(min(max(n_long, 0), n // 2))
    ns = int(min(max(n_short, 0), n - nl))
    rng = np.random.default_rng(seed)
    w = pd.DataFrame(0.0, index=index, columns=symbols)
    for i in range(len(index)):
        pick = rng.choice(n, size=nl + ns, replace=False)
        longs, shorts = pick[:nl], pick[nl:nl + ns]
        if nl:
            w.iloc[i, longs] = 0.5 / nl
        if ns:
            w.iloc[i, shorts] = -0.5 / ns
    return w


def shuffle_returns(returns, seed: int = 0) -> pd.Series:
    """Permutation aleatoire des valeurs (garde l'index)."""
    r = pd.Series(returns).copy()
    vals = np.random.default_rng(seed).permutation(r.to_numpy())
    return pd.Series(vals, index=r.index)
