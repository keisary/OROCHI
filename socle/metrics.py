"""Métriques OROCHI-FX : Sharpe, t, maxDD, DSR (Bailey & López de Prado), résumé."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER = 0.5772156649015329


def _clean(returns) -> np.ndarray:
    r = np.asarray(pd.Series(returns).to_numpy(), dtype=float)
    return r[np.isfinite(r)]


def sharpe(returns, periods_per_year: int) -> float:
    r = _clean(returns)
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(periods_per_year))


def t_stat(returns) -> float:
    r = _clean(returns)
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(len(r)))


def max_drawdown(returns) -> float:
    r = _clean(returns)
    if len(r) == 0:
        return float("nan")
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def total_return(returns) -> float:
    r = _clean(returns)
    return float(np.prod(1.0 + r) - 1.0) if len(r) else float("nan")


def deflated_sharpe_ratio(returns, n_trials: int) -> float:
    """DSR (Bailey & López de Prado 2014) pour un Sharpe périodique (non annualisé).

    SR0 = sqrt(1/(T-1)) [(1-γ) Φ⁻¹(1-1/N) + γ Φ⁻¹(1-1/(N e))]  (γ = constante d'Euler)
    DSR = Φ( (SR - SR0) sqrt(T-1) / sqrt(1 - γ3 SR + (γ4-1)/4 SR²) )
    n_trials = 1 => SR0 = 0.
    """
    r = _clean(returns)
    T = len(r)
    if T < 3 or n_trials < 1:
        return float("nan")
    sd = r.std(ddof=1)
    if sd == 0:
        return float("nan")
    sr = float(r.mean() / sd)
    if n_trials == 1:
        sr0 = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr0 = float(np.sqrt(1.0 / (T - 1)) * ((1.0 - EULER) * z1 + EULER * z2))
    s = pd.Series(r)
    g3 = float(s.skew())
    g4 = float(s.kurt() + 3.0)  # kurtosis non-excess
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        return float("nan")
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(denom)
    return float(norm.cdf(z))


def summarize(
    returns,
    turnover=None,
    periods_per_year: int = 6240,
    n_trials: int = 1,
) -> dict:
    """Résumé métrique d'une série de rendements nets (par barre)."""
    r = pd.Series(returns).astype(float)
    out = {
        "n_bars": int(r.notna().sum()),
        "sharpe": sharpe(r, periods_per_year),
        "t_stat": t_stat(r),
        "max_drawdown": max_drawdown(r),
        "total_return": total_return(r),
        "dsr": deflated_sharpe_ratio(r, n_trials),
        "n_trials": int(n_trials),
    }
    if turnover is not None:
        out["turnover"] = float(pd.Series(turnover).mean())
    return out
