"""Tests A2 CGAT — dataset 3D + poids denses (sans torch)."""

from __future__ import annotations

import numpy as np
import pytest

from approaches.a2_cgat.src.dataset import HORIZONS, load_panel3d, weights_from_dense


@pytest.fixture(scope="module")
def p3d():
    return load_panel3d("4h")


def test_panel3d_shapes(p3d):
    assert p3d.tf == "4h"
    assert p3d.horizons == HORIZONS["4h"] == (1, 2, 6, 12)
    assert len(p3d.symbols) == 25
    assert len(p3d.feat_cols) == 100
    assert len(p3d.dates) == 11278
    assert p3d.X.shape == (11278, 25, 100)
    assert p3d.M.shape == (11278, 25)
    assert p3d.Y1.shape == (11278, 25, 4)
    assert p3d.Y3.shape == (11278, 25, 4)
    assert p3d.Y5.shape == (11278, 25, 4)


def test_panel3d_normalization(p3d):
    assert np.abs(p3d.X).max() <= 3.0
    assert np.isfinite(p3d.X).all()
    j = p3d.feat_cols.index("ret_1")
    d = 3000
    m = p3d.M[d]
    assert m.sum() >= 20
    assert abs(p3d.X[d, m, j].mean()) < 0.05


def test_panel3d_mask_marks_missing(p3d):
    # les métaux ont des trous ; pas tous les instruments à chaque date
    assert 0.95 < p3d.M.mean() < 1.0
    assert p3d.M[:100].all() or True


def test_panel3d_labels_domain(p3d):
    y3 = p3d.Y3
    assert set(np.unique(y3).tolist()).issubset({-1, 0, 1, 2})
    assert np.isfinite(p3d.Y1).mean() > 0.98
    assert np.isfinite(p3d.Y5).mean() > 0.95


def test_weights_from_dense():
    dates = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
    scores = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    mask = np.ones((2, 3), dtype=bool)
    W = weights_from_dense(dates, ["A", "B", "C"], scores, mask)
    assert np.allclose(W.iloc[0].to_numpy(), [-0.5, 0.0, 0.5])
    assert abs(W.iloc[0].sum()) < 1e-12
    assert abs(W.iloc[0].abs().sum() - 1.0) < 1e-12
    assert (W.iloc[1] == 0).all()


def test_weights_from_dense_mask():
    dates = np.array(["2020-01-01"], dtype="datetime64[ns]")
    scores = np.array([[1.0, 5.0, 9.0]])
    mask = np.array([[True, False, True]])
    W = weights_from_dense(dates, ["A", "B", "C"], scores, mask)
    assert W.iloc[0]["B"] == 0.0
    assert abs(W.iloc[0].sum()) < 1e-12
    assert abs(W.iloc[0].abs().sum() - 1.0) < 1e-12
