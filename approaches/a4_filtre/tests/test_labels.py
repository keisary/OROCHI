"""Tests des labels triple-barrière (chemin jouet, ordre de touche, barrières après t)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a4_filtre.src.labels import barrier_sigma, triple_barrier_labels


def _toy(highs, lows, closes, side, sigma=0.02, horizon=4, k=1.5):
    c = np.asarray(closes, dtype=float).reshape(-1, 1)
    h = np.asarray(highs, dtype=float).reshape(-1, 1)
    l = np.asarray(lows, dtype=float).reshape(-1, 1)
    s = np.full_like(c, float(side))
    sg = np.full_like(c, float(sigma))
    return triple_barrier_labels(c, h, l, s, sg, horizon=horizon, k=k)[:, 0]


def test_long_success_first_vs_fail_first():
    # entrée 100, sigma 0.02, k=1.5 -> barrières 103 / 97
    h_succ = [100, 101, 103.5, 100, 100]
    l_succ = [100, 99.5, 99, 100, 100]
    lab = _toy(h_succ, l_succ, [100] * 5, side=+1)
    assert lab[0] == 1.0  # succès touché à h=2

    # l'échec est touché à h=1 AVANT le succès (h=2) -> label 0
    h_fail = [100, 100.5, 103.5, 100, 100]
    l_fail = [100, 96.5, 90, 100, 100]
    lab2 = _toy(h_fail, l_fail, [100] * 5, side=+1)
    assert lab2[0] == 0.0
    # les fenêtres incomplètes (t+4 >= T) restent NaN
    assert np.isnan(lab[-1]) and np.isnan(lab2[-1])


def test_both_barriers_same_bar_is_conservative_zero():
    h = [100, 104, 100, 100, 100]
    l = [100, 96, 100, 100, 100]
    lab = _toy(h, l, [100] * 5, side=+1)
    assert lab[0] == 0.0


def test_short_symmetry():
    # short : succès si low <= 97, échec si high >= 103
    h_ok = [100, 100.5, 101.5, 100, 100]
    l_ok = [100, 99, 96.5, 100, 100]
    assert _toy(h_ok, l_ok, [100] * 5, side=-1)[0] == 1.0

    h_ko = [100, 104, 100, 100, 100]
    l_ko = [100, 98.5, 98.0, 100, 100]
    assert _toy(h_ko, l_ko, [100] * 5, side=-1)[0] == 0.0


def test_time_barrier_is_zero():
    h = [100, 101, 101.5, 100.5, 100]
    l = [100, 99, 98.5, 99.5, 100]
    lab = _toy(h, l, [100] * 5, side=+1)
    assert lab[0] == 0.0  # aucune barrière touchée en 4 barres


def test_barriers_strictly_after_t():
    """Les high/low de la barre de signal t ne doivent pas compter (entrée = close[t])."""
    # barre 0 extrême (haute ET basse) mais chemin futur plat/calme
    h = [150, 100.5, 100.5, 100.5, 100.5]
    l = [50, 99.5, 99.5, 99.5, 99.5]
    lab = _toy(h, l, [100] * 5, side=+1, horizon=4)
    assert lab[0] == 0.0  # pas de succès déclenché par la barre t elle-même

    # changer high/low de la barre 0 ne change pas le label de t=0
    h2 = [999, 100.5, 100.5, 100.5, 100.5]
    l2 = [1, 99.5, 99.5, 99.5, 99.5]
    assert _toy(h2, l2, [100] * 5, side=+1, horizon=4)[0] == lab[0]


def test_barrier_sigma_is_causal_and_scales_with_sqrt_h():
    ret = pd.DataFrame({"A": [0.01, -0.02, 0.015, 0.0, 0.01] * 8})
    s = barrier_sigma(ret, window=20, horizon=14)
    assert bool(s.iloc[:19].isna().to_numpy().all())
    vol = ret["A"].iloc[:20].std(ddof=1)
    assert np.isclose(s["A"].iloc[19], vol * np.sqrt(14))
    # modifier le futur ne change pas sigma au temps t
    ret2 = ret.copy()
    ret2.iloc[25:] *= 10.0
    s2 = barrier_sigma(ret2, window=20, horizon=14)
    assert np.allclose(s.iloc[:20].to_numpy(), s2.iloc[:20].to_numpy(), equal_nan=True)
