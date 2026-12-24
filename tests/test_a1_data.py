"""Tests A1 MHTN — données (sans torch) : panneau normalisé, fenêtres causales, poids."""

from __future__ import annotations

import numpy as np
import pytest

from approaches.a1_mhtn.src.dataset import HORIZONS, build_samples, load_panel, weights_from_scores


@pytest.fixture(scope="module")
def panel4():
    return load_panel("4h")


def test_panel_4h_shapes(panel4):
    assert panel4.tf == "4h"
    assert panel4.horizons == HORIZONS["4h"] == (1, 2, 6, 12)
    assert len(panel4.feat_cols) == 100
    assert len(panel4.symbols) == 25
    assert len(panel4.dates) == 11278
    for s in panel4.symbols:
        assert panel4.X[s].shape[1] == 100
        assert np.abs(panel4.X[s]).max() <= 3.0
        assert np.isfinite(panel4.X[s]).all()


def test_panel_dates_sorted_unique(panel4):
    assert np.all(np.diff(panel4.dates.astype("int64")) > 0)


def test_panel_dev_truncation(panel4):
    assert panel4.dates.max() <= np.datetime64("2021-12-31T23:59:59")


def test_cross_section_mean_near_zero(panel4):
    j = panel4.feat_cols.index("ret_1")
    d = panel4.dates[3000]
    vals = []
    for s in panel4.symbols:
        pos = np.searchsorted(panel4.ts[s], d)
        if pos < len(panel4.ts[s]) and panel4.ts[s][pos] == d:
            vals.append(panel4.X[s][pos, j])
    assert len(vals) >= 20
    assert abs(np.mean(vals)) < 0.05


def test_build_samples_causal_windows(panel4):
    dates = panel4.dates[1000:1012:4]
    T = 8
    sm = build_samples(panel4, dates, T)
    assert sm.X.shape[1:] == (T, 100)
    assert len(sm.sym) == len(sm.X) == len(sm.Y1) == len(sm.Y3) == len(sm.Y5)
    for i in range(min(8, len(sm.X))):
        sym = panel4.symbols[sm.sym[i]]
        d = dates[sm.d[i]]
        pos = int(np.searchsorted(panel4.ts[sym], d))
        assert panel4.ts[sym][pos] == d
        np.testing.assert_array_equal(sm.X[i], panel4.X[sym][pos - T + 1 : pos + 1])
        np.testing.assert_array_equal(sm.Y1[i], panel4.Y1[sym][pos])
        np.testing.assert_array_equal(sm.Y3[i], panel4.Y3[sym][pos])
        np.testing.assert_array_equal(sm.Y5[i], panel4.Y5[sym][pos])


def test_build_samples_no_future_in_window(panel4):
    """La fenêtre s'arrête à la date d'échantillonnage : aucune ligne postérieure."""
    dates = panel4.dates[2000:2004:2]
    sm = build_samples(panel4, dates, T=6)
    for i in range(len(sm.X)):
        sym = panel4.symbols[sm.sym[i]]
        d = dates[sm.d[i]]
        pos = int(np.searchsorted(panel4.ts[sym], d))
        assert panel4.ts[sym][pos] == d
        assert (panel4.ts[sym][pos - 5 : pos + 1] <= d).all()


def test_weights_from_scores_dollar_neutral():
    dates = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
    d = np.array([0, 0, 0, 1, 1, 1])
    sym = np.array([0, 1, 2, 0, 1, 2])
    scores = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
    W = weights_from_scores(dates, ["A", "B", "C"], d, sym, scores)
    assert np.allclose(W.iloc[0].to_numpy(), [-0.5, 0.0, 0.5])
    assert abs(W.iloc[0].sum()) < 1e-12
    assert abs(W.iloc[0].abs().sum() - 1.0) < 1e-12
    assert (W.iloc[1] == 0).all()


def test_weights_from_scores_missing_symbol():
    dates = np.array(["2020-01-01"], dtype="datetime64[ns]")
    d = np.array([0, 0])
    sym = np.array([0, 2])
    scores = np.array([1.0, 5.0])
    W = weights_from_scores(dates, ["A", "B", "C"], d, sym, scores)
    assert W.iloc[0]["B"] == 0.0
    assert abs(W.iloc[0].sum()) < 1e-12
    assert abs(W.iloc[0].abs().sum() - 1.0) < 1e-12
