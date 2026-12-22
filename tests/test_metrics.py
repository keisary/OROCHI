"""Tests des metriques OROCHI (sharpe, t, dd, DSR, PBO)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from socle.backtest.metrics import (
    deflated_sharpe_ratio,
    max_drawdown,
    pbo_cscv,
    sharpe,
    t_stat,
    turnover,
)


def test_sharpe_zero_variance():
    assert sharpe(pd.Series([0.01, 0.01, 0.01])) == 0.0


def test_sharpe_annualized_positive():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.015])
    s = sharpe(r, periods=365)
    assert s > 0
    expected = r.mean() / r.std(ddof=1) * np.sqrt(365)
    assert s == pytest.approx(expected)


def test_t_stat_matches_scipy():
    r = pd.Series([0.01, 0.03, 0.02, 0.04, -0.01, 0.02])
    assert t_stat(r) == pytest.approx(sps.ttest_1samp(r, 0.0).statistic)


def test_max_drawdown():
    eq = pd.Series([100.0, 120.0, 90.0, 110.0, 80.0, 130.0])
    assert max_drawdown(eq) == pytest.approx(1 - 80.0 / 120.0)


def test_turnover():
    w = pd.DataFrame({"a": [0.0, 0.5, 0.0], "b": [0.0, 0.5, 0.0]})
    # |dW|: 1.0 puis 1.0
    assert turnover(w) == pytest.approx(1.0)


def test_dsr_positive_and_decreases_with_trials():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 500))
    d1 = deflated_sharpe_ratio(r, n_trials=1)
    d100 = deflated_sharpe_ratio(r, n_trials=100)
    assert 0.5 < d1 <= 1.0
    assert d100 < d1


def test_dsr_negative_series_below_half():
    r = pd.Series([-0.001] * 50 + [0.0005] * 10)
    assert deflated_sharpe_ratio(r, n_trials=1) < 0.5


def test_pbo_stable_winner_is_zero():
    # colonne 0 gagne partout : le meilleur IS reste le meilleur OOS
    rng = np.random.default_rng(1)
    base = rng.normal(0, 0.01, size=(120, 4))
    base[:, 0] += 0.01
    P = pd.DataFrame(base)
    assert pbo_cscv(P, n_splits=10) == pytest.approx(0.0)


def test_pbo_random_matrix_in_range():
    rng = np.random.default_rng(2)
    P = pd.DataFrame(rng.normal(0, 0.01, size=(120, 6)))
    p = pbo_cscv(P, n_splits=10)
    assert 0.0 <= p <= 1.0
