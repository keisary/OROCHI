"""Tests méta-modèle : pas de look-ahead (shift 1 bar), purge, seuil et sizing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.walkforward import purged_splits

from approaches.a4_filtre.src.features import FEATURES
from approaches.a4_filtre.src.meta import (
    select_and_size, train_label_mask, walk_forward_predict, weights_from_selection,
)

SMALL_PARAMS = {
    "objective": "binary", "n_estimators": 25, "learning_rate": 0.1,
    "num_leaves": 7, "min_child_samples": 50, "random_state": 0,
    "n_jobs": 1, "deterministic": True, "force_col_wise": True, "verbose": -1,
}


def _signals(T=500, S=8, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=T, freq="D", tz="UTC")
    rows = []
    for t in range(T):
        for s in range(S):
            rows.append((t, f"S{s}", dates[t]))
    df = pd.DataFrame(rows, columns=["date_idx", "symbol", "ts"])
    n = len(df)
    r30 = rng.normal(0.0, 0.2, n)
    df["side"] = np.sign(r30)
    df["ret_30"] = r30
    df["vol_20"] = rng.uniform(0.01, 0.08, n)
    df["ret_5"] = rng.normal(0.0, 0.1, n)
    df["funding_z"] = rng.normal(0.0, 1.0, n)
    df["taker_ratio"] = rng.uniform(0.3, 0.7, n)
    df["dist_sma20"] = rng.normal(0.0, 0.05, n)
    df["age"] = df["date_idx"].to_numpy() * 1.0
    df["z_qvol30"] = rng.normal(0.0, 1.0, n)
    df["dispersion"] = rng.uniform(0.01, 0.05, n)
    df["beta_btc"] = rng.uniform(0.2, 2.0, n)
    # label informatif : dépend du signal et du bruit
    p = 0.5 + 0.15 * np.tanh(df["ret_30"].to_numpy() * df["side"].to_numpy() * 3.0) \
        + 0.15 * df["funding_z"].to_numpy() * 0.2
    lat = rng.uniform(0.0, 1.0, n)
    df["label"] = (lat < np.clip(p, 0.05, 0.95)).astype(float)
    return df


def test_no_lookahead_shift_one_bar_changes_predictions_and_weights():
    """Décaler les features d'une barre (shift 1) change les prédictions et les poids."""
    df = _signals()
    splits = list(purged_splits(500, 365, 90, 7))
    p1 = walk_forward_predict(df, splits, horizon=14, params=SMALL_PARAMS)
    te = (df["date_idx"] >= 372) & (df["date_idx"] < 462)
    assert p1[te].notna().all()

    # features décalées d'une barre dans le temps (même symbole)
    shifted = df.sort_values(["symbol", "date_idx"]).copy()
    shifted[FEATURES] = shifted.groupby("symbol")[FEATURES].shift(1)
    p2 = walk_forward_predict(shifted, splits, horizon=14, params=SMALL_PARAMS)
    p2 = p2.reindex(p1.index)
    assert not np.allclose(p1[te].to_numpy(), p2[te].to_numpy(), atol=1e-6), \
        "les prédictions ne réagissent pas au décalage des features"

    dates = pd.DatetimeIndex(sorted(df["ts"].unique()))
    syms = sorted(df["symbol"].unique())
    w1 = weights_from_selection(select_and_size(df, p1, 0.55), dates, syms)
    w2 = weights_from_selection(select_and_size(shifted, p2.reindex(shifted.index), 0.55),
                                dates, syms)
    assert not np.allclose(w1.to_numpy(), w2.to_numpy())


def test_train_mask_purges_label_horizon_before_test():
    df = _signals(T=120, S=2)
    mask = train_label_mask(df, tr_start=0, tr_end=365, test_start=372, horizon=14)
    kept = df.loc[mask, "date_idx"]
    assert mask.sum() > 0
    assert (kept + 14 < 372).all()
    # les lignes de la fenêtre train trop proches du test sont exclues
    late = df["date_idx"].between(358, 364)
    assert not mask[late].any()


def test_select_and_size_threshold_and_sizing():
    sig = pd.DataFrame({
        "ts": pd.to_datetime(["2022-01-01"] * 4 + ["2022-01-02"] * 2, utc=True),
        "symbol": ["A", "B", "C", "D", "A", "B"],
        "side": [1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
    })
    prob = pd.Series([0.70, 0.55, 0.60, 0.80, 0.90, 0.65], index=sig.index)
    sel = select_and_size(sig, prob, threshold=0.55)
    # p == seuil exclu (B jour 1), p < seuil exclu
    assert set(zip(sel["ts"].dt.day, sel["symbol"])) == {(1, "A"), (1, "C"), (1, "D"), (2, "A"), (2, "B")}
    # taille ∝ (p - seuil) : A(0.70)->0.15, C(0.60)->0.05, D(0.80)->0.25
    assert np.isclose(sel.loc[sel["symbol"] == "A", "weight_raw"].iloc[0], 0.15)
    assert np.isclose(sel.loc[sel["symbol"] == "C", "weight_raw"].iloc[0], -0.05)
    assert np.isclose(sel.loc[sel["symbol"] == "D", "weight_raw"].iloc[0], 0.25)

    dates = pd.DatetimeIndex(sorted(sig["ts"].unique()))
    w = weights_from_selection(sel, dates, ["A", "B", "C", "D"])
    # |w| = 1 chaque jour investi ; signes conservés : C short < 0
    assert np.allclose(w.abs().sum(axis=1).to_numpy(), [1.0, 1.0])
    assert w.loc[dates[0], "A"] > 0 and w.loc[dates[0], "C"] < 0 and w.loc[dates[0], "B"] == 0.0
    day1 = w.loc[dates[0]]
    assert np.isclose(abs(day1["A"]) / abs(day1["C"]), 0.15 / 0.05)
    # un jour sans sélection -> poids nuls
    sel2 = select_and_size(sig, prob, threshold=0.99)
    w2 = weights_from_selection(sel2, dates, ["A", "B", "C", "D"])
    assert np.allclose(w2.to_numpy(), 0.0)
