"""Tests bootstrap conditionnel par regime : etanches au futur, conditionnement respecte."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a5_monde.src.generator import ConditionalBlockBootstrap


def _data(n_days: int = 200, n_syms: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D", tz="UTC")
    rets = pd.DataFrame(rng.normal(0, 0.03, size=(n_days, n_syms)), index=dates,
                        columns=[f"S{j}" for j in range(n_syms)])
    fund = pd.DataFrame(rng.normal(0, 1e-4, size=(n_days, n_syms)), index=dates,
                        columns=rets.columns)
    reg = pd.DataFrame({"regime": (np.arange(n_days) // 40) % 4}, index=dates)
    return rets, fund, reg


def test_bootstrap_blocks_never_use_data_after_fit_end():
    rets, fund, reg = _data()
    fit_end = rets.index[150]
    rets2 = rets.copy()
    rets2.loc[rets2.index > fit_end] = 999.0  # sentinelle future
    fund2 = fund.copy()
    fund2.loc[fund2.index > fit_end] = 777.0
    boot = ConditionalBlockBootstrap(rets2, fund2, reg, window=20, fit_end=fit_end)
    rng = np.random.default_rng(0)
    for r in boot.available_regimes():
        for _ in range(20):
            b, f = boot.sample_block(r, rng)
            assert b.shape == (20, 6)
            assert not np.isclose(b, 999.0).any()
            assert not np.isclose(f, 777.0).any()
    world_r, world_f = boot.sample_world(12, seed=0)
    assert world_r.shape == (240, 6)
    assert not np.isclose(world_r, 999.0).any()
    assert not np.isclose(world_f, 777.0).any()


def test_bootstrap_conditioning_matches_regime_at_previous_day():
    rets, fund, reg = _data()
    boot = ConditionalBlockBootstrap(rets, fund, reg, window=20)
    # chaque bloc du regime r doit demarrer a un jour j ou regime[j-1] == r
    reg_arr = reg["regime"].to_numpy()
    for r in range(4):
        starts = boot.starts_by_regime[r]
        assert starts.size > 0
        for j in starts[:10]:
            assert reg_arr[j - 1] == r
            assert j + 20 <= len(rets)
    # scenario conditionne : tous les blocs viennent du regime demande
    for r in range(4):
        sr, sf = boot.sample_scenario(r, 4, seed=1)
        assert sr.shape == (80, 6) and sf.shape == (80, 6)
    # transition : lignes stochastiques
    assert np.allclose(boot.transition.sum(axis=1), 1.0)
    assert boot.transition.shape == (4, 4)


def test_bootstrap_deterministic_with_seed():
    rets, fund, reg = _data()
    boot = ConditionalBlockBootstrap(rets, fund, reg, window=20)
    a1, f1 = boot.sample_world(10, seed=42)
    a2, f2 = boot.sample_world(10, seed=42)
    assert np.array_equal(a1, a2) and np.array_equal(f1, f2)
