"""Tests A3 PPO-PF — données de décision : étapes, rendement open→open, masques (sans torch)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.a3_ppo_pf.src.data import fold_steps, load_steps
from socle.config import DEV_END

PANEL4 = "D:/OROCHI/data/panels/fx_4h.parquet"


@pytest.fixture(scope="module")
def steps4():
    return load_steps("4h", 12)


def test_steps_shapes(steps4):
    D = len(steps4.dates_all)
    K = len(steps4.idx)
    assert D == 11278
    assert 900 <= K <= D // 12 + 1
    assert steps4.X.shape == (K, 25, 100)
    assert steps4.RF.shape == (K, 25)
    assert steps4.SP.shape == (K, 25)
    assert steps4.mask.shape == (K, 25)
    assert steps4.stride == 12
    assert steps4.horizons == (1, 2, 6, 12)


def test_steps_index_spacing(steps4):
    d = np.diff(steps4.idx)
    assert (d == 12).all()
    assert steps4.idx[0] == 0
    assert (steps4.idx < len(steps4.dates_all) - 13).all()


def test_steps_dates_alignment(steps4):
    assert np.array_equal(steps4.dates, steps4.dates_all[steps4.idx])


def test_rf_formula_matches_manual(steps4):
    p = pd.read_parquet(PANEL4, columns=["ts", "symbol", "open"])
    p = p[p["ts"] <= DEV_END].copy()
    p["ts"] = p["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    opens = p.pivot(index="ts", columns="symbol", values="open").reindex(steps4.dates_all)[steps4.symbols]
    o = opens.to_numpy(dtype=np.float64)
    for k in (0, 5, 100, len(steps4.idx) - 1):
        d = int(steps4.idx[k])
        if d + 1 + 12 >= len(o):
            continue
        for s in (0, 7, 24):
            exp = o[d + 1 + 12, s] / o[d + 1, s] - 1.0
            if np.isfinite(exp):
                assert steps4.mask[k, s]
                assert steps4.RF[k, s] == pytest.approx(exp, rel=1e-5, abs=1e-8)


def test_mask_implies_finite_rf(steps4):
    assert np.isfinite(steps4.RF[steps4.mask]).all()
    assert steps4.mask.mean() > 0.95


def test_fold_steps_subset(steps4):
    i_range = np.arange(100, 500)
    sub = fold_steps(steps4, i_range)
    assert ((sub.idx >= 100) & (sub.idx <= 500)).all()
    assert len(sub.idx) == ((steps4.idx >= 100) & (steps4.idx <= 500)).sum()
    assert sub.dates_all is steps4.dates_all
