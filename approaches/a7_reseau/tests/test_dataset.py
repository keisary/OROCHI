"""Tests de l'univers, des features, des cibles et du caractère causal du dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a7_reseau.src.panel import (
    RAW_FEATURES, build_dataset, eligibility, oos_mask, wide_matrices,
)
from approaches.a7_reseau.tests.helpers import make_synthetic_panel


def test_eligibility_top50_rule_and_history():
    panel, dates = make_synthetic_panel(n_days=80, n_symbols=12, seed=4)
    elig = eligibility(panel, top=6, min_history=30, lookback=30)
    assert list(elig.index) == list(dates)
    assert elig.iloc[:29].sum().sum() == 0, "pas d'éligible avant 30 jours d'historique"
    assert (elig.sum(axis=1) <= 6).all()
    # reproduit la règle : rolling(30).median() du quote_volume, rang <= top, hist >= 30
    qv = panel.pivot_table(index="ts", columns="symbol", values="quote_volume",
                           aggfunc="last").sort_index()
    med = qv.rolling(30, min_periods=30).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    expected = ((rank <= 6) & (hist >= 30)).fillna(False)
    assert elig.equals(expected)
    # à partir du jour 29, il y a exactement 6 éligibles (12 symboles, historique complet)
    assert (elig.iloc[29:].sum(axis=1) == 6).all()


def test_dataset_shapes_masks_and_cross_sectional_zscore():
    panel, dates = make_synthetic_panel(n_days=120, n_symbols=12, seed=5)
    data = build_dataset(panel, dates, top=6, min_history=30, max_nodes=6,
                         corr_window=10, corr_min_periods=5)
    T = len(dates)
    N, F = 6, len(RAW_FEATURES)
    assert data["X"].shape == (T, N, F)
    assert data["C"].shape == (T, N, N)
    assert data["mask"].shape == (T, N)
    assert data["y"].shape == (T, N)
    assert data["ymask"].shape == (T, N)
    assert data["n_nodes"][:29].sum() == 0
    assert (data["n_nodes"][29:] == 6).all()
    # sym_idx cohérent avec le masque
    assert (data["sym_idx"][data["mask"]] >= 0).all()
    assert (data["sym_idx"][~data["mask"]] == -1).all()
    # features z-scorées par date : moyenne ~0, écart-type ~1 (avant clip ±5)
    i = 80
    xi = data["X"][i, :6].astype(float)
    assert np.allclose(xi.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(xi.std(axis=0), 1.0, atol=0.05)
    assert (np.abs(data["X"]) <= 5.0 + 1e-6).all()
    assert np.isfinite(data["X"]).all() and np.isfinite(data["C"]).all()
    # corrélations : diag 0, symétriques
    C = data["C"][i, :6, :6]
    assert np.allclose(np.diag(C), 0.0)
    assert np.allclose(C, C.T, atol=1e-6)
    assert (data["ymask"] <= data["mask"]).all()


def test_target_is_fwd_ret_7_cross_sectional_zscore():
    panel, dates = make_synthetic_panel(n_days=120, n_symbols=12, seed=6)
    data = build_dataset(panel, dates, top=6, min_history=30, max_nodes=6,
                         corr_window=10, corr_min_periods=5, target_horizon=7)
    closes = data["closes"]
    syms = data["symbols"]
    i = 90
    sel = data["sym_idx"][i, :6]
    fwd = (closes.shift(-7) / closes - 1.0).iloc[i, sel].to_numpy(dtype=float)
    z = (fwd - fwd.mean()) / fwd.std()
    expected = np.clip(z, -3.0, 3.0)
    assert np.allclose(data["y"][i, :6], expected, atol=1e-4)
    assert data["ymask"][i, :6].all()
    # la cible utilise le futur à 7 jours : tronquer le panel à i+6 retire la cible
    p_cut = panel[panel["ts"] <= dates[i + 6]]
    d_cut = build_dataset(p_cut, dates[:i + 7], top=6, min_history=30, max_nodes=6,
                          corr_window=10, corr_min_periods=5, target_horizon=7)
    assert not d_cut["ymask"][i].any(), "sans close[i+7], pas de cible à i"


def test_dataset_features_and_graph_depend_only_on_past_bars():
    panel, dates = make_synthetic_panel(n_days=120, n_symbols=12, seed=7)
    base = build_dataset(panel, dates, top=6, min_history=30, max_nodes=6,
                         corr_window=10, corr_min_periods=5)
    t0 = 90
    rng = np.random.default_rng(123)
    pert = panel.copy()
    future = pert["ts"] > dates[t0]
    for col in ("open", "high", "low", "close", "quote_volume"):
        pert.loc[future, col] = pert.loc[future, col].to_numpy() * rng.uniform(
            0.5, 2.0, size=int(future.sum()))
    pert.loc[future, "funding"] = rng.normal(0.0, 0.001, size=int(future.sum()))
    alt = build_dataset(pert, dates, top=6, min_history=30, max_nodes=6,
                        corr_window=10, corr_min_periods=5)
    # features, graphe, masque, univers inchangés jusqu'à t0 inclus
    assert np.allclose(base["X"][:t0 + 1], alt["X"][:t0 + 1])
    assert np.allclose(base["C"][:t0 + 1], alt["C"][:t0 + 1])
    assert np.array_equal(base["mask"][:t0 + 1], alt["mask"][:t0 + 1])
    assert np.array_equal(base["sym_idx"][:t0 + 1], alt["sym_idx"][:t0 + 1])
    # les cibles jusqu'à t0-7 (fenêtre 7 j entièrement <= t0) sont inchangées
    assert np.allclose(base["y"][:t0 - 6], alt["y"][:t0 - 6])
    # et elles changent bien après (le futur modifié affecte les cibles suivantes)
    assert not np.allclose(base["y"][t0 + 10], alt["y"][t0 + 10])


def test_oos_mask_is_union_of_purged_test_windows():
    from socle.backtest.walkforward import purged_splits
    n = 1000
    mask = oos_mask(n, train=365, test=90, embargo=7)
    expected = np.zeros(n, dtype=bool)
    for tr_s, tr_e, te_s, te_e in purged_splits(n, 365, 90, 7):
        assert te_s == tr_e + 7, "embargo respecté"
        expected[te_s:te_e] = True
    assert np.array_equal(mask, expected)
    assert not mask[:365 + 7].any()
    # fenêtres de train et de test disjointes
    for tr_s, tr_e, te_s, te_e in purged_splits(n, 365, 90, 7):
        assert set(range(tr_s, tr_e)).isdisjoint(range(te_s, te_e))
