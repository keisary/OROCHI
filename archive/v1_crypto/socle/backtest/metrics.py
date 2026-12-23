"""Metriques du socle OROCHI : Sharpe, t-stat, drawdown, turnover, DSR, PBO.

DSR = Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), porte depuis
ATLAS (meme formule, meme convention : SR par periode, n_trials).
PBO = Probability of Backtest Overfitting par CSCV (Bailey, Borwein,
Lopez de Prado, Zhu 2017).
"""
from __future__ import annotations

import math
from itertools import combinations
from statistics import NormalDist

import numpy as np
import pandas as pd

_EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()


def _arr(x) -> np.ndarray:
    a = np.asarray(pd.Series(x, dtype="float64"), dtype=float)
    a = a[np.isfinite(a)]
    return a


def sharpe(returns, periods: int = 365) -> float:
    """Sharpe annualise (mean / std ddof=1 * sqrt(periods)). 0.0 si variance nulle."""
    a = _arr(returns)
    if a.size < 2:
        return 0.0
    sd = a.std(ddof=1)
    if sd <= 0:
        return 0.0
    return float(a.mean() / sd * math.sqrt(periods))


def t_stat(returns) -> float:
    """t de Student du rendement moyen (H0: moyenne nulle)."""
    a = _arr(returns)
    if a.size < 2:
        return 0.0
    sd = a.std(ddof=1)
    if sd <= 0:
        return 0.0
    return float(a.mean() / (sd / math.sqrt(a.size)))


def max_drawdown(equity) -> float:
    """Drawdown max (fraction positive du pic)."""
    a = np.asarray(pd.Series(equity, dtype="float64"), dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return 0.0
    peak = np.maximum.accumulate(a)
    dd = (peak - a) / peak
    return float(max(0.0, dd.max()))


def turnover(weights: pd.DataFrame) -> float:
    """Turnover moyen par periode : mean(sum |dW|) hors premiere ligne."""
    w = weights.fillna(0.0)
    d = w.diff().abs().sum(axis=1).iloc[1:]
    return float(d.mean()) if len(d) else 0.0


def deflated_sharpe_ratio(returns, n_trials: int = 1, sr_benchmark: float = 0.0) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) dans [0, 1].

    SR par periode = mean / std(ddof=1). SR0 = sr_benchmark + E[max SR] sur
    n_trials essais (variance inter-essais estimee a 1/T).
    """
    r = _arr(returns)
    t = len(r)
    if t < 2:
        return 0.0
    mean = float(r.mean())
    sd = float(r.std(ddof=1))
    if sd <= 0:
        return 0.0
    sr = mean / sd
    m2 = float(((r - mean) ** 2).mean())
    if m2 <= 0:
        return 0.0
    skew = float(((r - mean) ** 3).mean()) / (m2 ** 1.5)
    kurt = float(((r - mean) ** 4).mean()) / (m2 ** 2)
    n = max(1, int(n_trials))
    expected_max = 0.0
    if n > 1:
        z1 = _NORMAL.inv_cdf(1.0 - 1.0 / n)
        z2 = _NORMAL.inv_cdf(1.0 - 1.0 / (n * math.e))
        expected_max = math.sqrt(1.0 / t) * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)
    sr0 = float(sr_benchmark) + expected_max
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom <= 0:
        denom = 1e-12
    z = (sr - sr0) * math.sqrt(t - 1) / math.sqrt(denom)
    return float(min(1.0, max(0.0, _NORMAL.cdf(z))))


def _sr_cols(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = np.where(sd > 0, mu / sd, 0.0)
    return np.nan_to_num(sr, nan=0.0, posinf=0.0, neginf=0.0)


def pbo_cscv(perf_matrix, n_splits: int = 10) -> float:
    """Probability of Backtest Overfitting par CSCV.

    ``perf_matrix`` : T x N (lignes = periodes, colonnes = configurations).
    Retourne la fraction des combinaisons ou le meilleur IS a un rang OOS <= median
    (logit <= 0). 0.0 = pas d'evidence d'overfitting ; ~1 = overfitting.
    """
    m = np.asarray(perf_matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] < 4 or m.shape[1] < 2:
        return float("nan")
    t, n = m.shape
    s = int(n_splits)
    if s % 2:
        s -= 1
    s = min(s, t)
    if s % 2:
        s -= 1
    if s < 2:
        return float("nan")
    blocks = list(np.array_split(np.arange(t), s))
    half = s // 2
    count = 0
    total = 0
    for comb in combinations(range(s), half):
        is_idx = np.concatenate([blocks[i] for i in comb])
        rest = [i for i in range(s) if i not in comb]
        oos_idx = np.concatenate([blocks[i] for i in rest])
        is_scores = _sr_cols(m[is_idx])
        oos_scores = _sr_cols(m[oos_idx])
        j = int(np.argmax(is_scores))
        less = float(np.sum(oos_scores < oos_scores[j]))
        equal = float(np.sum(oos_scores == oos_scores[j])) - 1.0
        rank = less + 1.0 + equal / 2.0
        omega = rank / (n + 1.0)
        lam = math.log(omega / (1.0 - omega))
        count += int(lam <= 0.0)
        total += 1
    return float(count / total) if total else float("nan")


def summarize_metrics(returns, weights: pd.DataFrame | None = None,
                      n_trials: int = 1, periods: int = 365) -> dict:
    """Resume standard d'un backtest OROCHI."""
    r = pd.Series(returns, dtype="float64").dropna()
    eq = (1.0 + r).cumprod()
    out = {
        "n_periods": int(len(r)),
        "total_return": float(eq.iloc[-1] - 1.0) if len(eq) else 0.0,
        "sharpe": sharpe(r, periods=periods),
        "t_stat": t_stat(r),
        "max_drawdown": max_drawdown(eq) if len(eq) else 0.0,
        "dsr": deflated_sharpe_ratio(r, n_trials=n_trials),
        "n_trials": int(n_trials),
    }
    if weights is not None:
        out["turnover"] = turnover(weights)
    return out
