"""Méta-classifieur LightGBM : walk-forward purgé + construction des poids filtrés."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES

# Configuration pré-enregistrée (A4-E01 / A4-E02) — ne pas modifier sans nouvel essai.
MODEL_PARAMS: dict = {
    "objective": "binary",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": 4,
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}

MIN_TRAIN_ROWS = 200


def train_label_mask(signals: pd.DataFrame, tr_start: int, tr_end: int,
                     test_start: int, horizon: int) -> pd.Series:
    """Lignes d'entraînement valides : fenêtre train, label connu, purge horizon.

    Un signal à t utilise les barres t+1..t+H pour son label : on exige
    t + H < test_start pour qu'aucune information de la fenêtre test ne fuite
    dans les labels d'entraînement (purge plus stricte que l'embargo 7j car H=14).
    """
    idx = signals["date_idx"]
    return (
        (idx >= tr_start)
        & (idx < tr_end)
        & (idx + int(horizon) < int(test_start))
        & signals["label"].notna()
    )


def fit_classifier(train: pd.DataFrame, params: dict | None = None):
    """Entraîne un LGBMClassifier binaire sur les features pré-enregistrées."""
    from lightgbm import LGBMClassifier

    p = dict(MODEL_PARAMS if params is None else params)
    X = train[FEATURES].to_numpy(dtype=float)
    y = train["label"].to_numpy(dtype=float).astype(int)
    clf = LGBMClassifier(**p)
    clf.fit(X, y)
    return clf


def walk_forward_predict(signals: pd.DataFrame, splits, horizon: int,
                         params: dict | None = None) -> pd.Series:
    """Probabilité p(win) OOS pour chaque signal des fenêtres test.

    Un modèle est ré-entraîné par fold sur les signaux de la fenêtre train
    (365 j), après purge des labels dont l'horizon dépasse test_start.
    """
    prob = pd.Series(np.nan, index=signals.index, dtype=float)
    if signals.empty:
        return prob
    for tr_s, tr_e, te_s, te_e in splits:
        tr_mask = train_label_mask(signals, tr_s, tr_e, te_s, horizon)
        te_mask = (signals["date_idx"] >= te_s) & (signals["date_idx"] < te_e)
        if int(tr_mask.sum()) < MIN_TRAIN_ROWS or int(te_mask.sum()) == 0:
            continue
        clf = fit_classifier(signals.loc[tr_mask], params)
        Xte = signals.loc[te_mask, FEATURES].to_numpy(dtype=float)
        prob.loc[te_mask] = clf.predict_proba(Xte)[:, 1]
    return prob


def select_and_size(signals: pd.DataFrame, prob: pd.Series, threshold: float) -> pd.DataFrame:
    """Filtre p > seuil et taille ∝ (p - seuil), côté = side du signal primaire.

    Retourne une table longue (ts, symbol, side, prob, weight_raw) des lignes retenues.
    """
    keep = prob.notna() & (prob.to_numpy() > float(threshold))
    out = signals.loc[keep, ["ts", "symbol", "side"]].copy()
    out["prob"] = prob.loc[keep].to_numpy()
    out["weight_raw"] = out["side"].to_numpy() * (out["prob"].to_numpy() - float(threshold))
    return out.reset_index(drop=True)


def weights_from_selection(selected: pd.DataFrame, dates: pd.DatetimeIndex,
                           symbols) -> pd.DataFrame:
    """Pivot des poids renormalisés |w|=1 chaque jour (0 les jours sans sélection)."""
    w = pd.DataFrame(0.0, index=dates, columns=list(symbols))
    if selected.empty:
        return w
    raw = selected.pivot_table(index="ts", columns="symbol", values="weight_raw",
                               aggfunc="sum").reindex(index=dates, columns=w.columns).fillna(0.0)
    den = raw.abs().sum(axis=1).replace(0.0, np.nan)
    return raw.div(den, axis=0).fillna(0.0)
