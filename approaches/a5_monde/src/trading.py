"""Modele supervise A5 (HistGradientBoosting, equivalent sklearn de LightGBM), poids et
evaluation walk-forward purge.

- features : prix uniquement (prix/synthetique partagent le meme schema) ;
- label : z-score cross-sectionnel du rendement t -> t+1 ;
- poids : z-score cross-sectionnel des predictions, borne +/-2 sigma, dollar-neutre,
  |w| = 1 chaque jour ;
- walk-forward : train 365 / test 90 / embargo 7 (socle.backtest.walkforward.purged_splits).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits

from .features import FEATURE_COLS, build_dataset

MODEL_PARAMS = dict(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=50,
                    l2_regularization=1.0, early_stopping=False, random_state=0)


def make_model(seed: int = 0) -> HistGradientBoostingRegressor:
    params = dict(MODEL_PARAMS)
    params["random_state"] = int(seed)
    return HistGradientBoostingRegressor(**params)


def fit_model(train_df: pd.DataFrame, seed: int = 0) -> HistGradientBoostingRegressor:
    model = make_model(seed)
    model.fit(train_df[FEATURE_COLS].to_numpy(dtype=np.float64),
              train_df["y"].to_numpy(dtype=np.float64))
    return model


def predict_df(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict(df[FEATURE_COLS].to_numpy(dtype=np.float64))


def scores_to_weights(scores: pd.DataFrame, clip_z: float = 2.0) -> pd.DataFrame:
    """Scores (dates x symboles) -> poids dollar-neutres, |w|=1 chaque date."""
    s = scores.astype(float)
    mu = s.mean(axis=1)
    sd = s.std(axis=1, ddof=0).replace(0.0, np.nan)
    z = s.sub(mu, axis=0).div(sd, axis=0).clip(-clip_z, clip_z)
    z = z.sub(z.mean(axis=1), axis=0)
    den = z.abs().sum(axis=1).replace(0.0, np.nan)
    return z.div(den, axis=0).fillna(0.0)


def oos_mask(n: int, train: int = 365, test: int = 90, embargo: int = 7) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for _ts, _te, ss, se in purged_splits(n, train, test, embargo):
        m[ss:se] = True
    return m


def walk_forward(weights_index: pd.DatetimeIndex, columns, rets: pd.DataFrame,
                 eligible: pd.DataFrame, augmenter=None, synthetic_ratio: float = 1.0,
                 train: int = 365, test: int = 90, embargo: int = 7,
                 seed: int = 0, min_rows: int = 200,
                 score_smooth: int = 1) -> tuple[pd.DataFrame, list[dict]]:
    """Genere les poids OOS par walk-forward purge.

    ``augmenter(train_dates, seed)`` retourne un DataFrame synthetique (meme schema que
    build_dataset) ou None ; il ne doit utiliser que les donnees <= derniere date train.
    ``score_smooth`` > 1 : moyenne glissante causale des scores sur les jours de test
    precedents (reduit le turnover sans look-ahead).
    """
    dates = pd.DatetimeIndex(weights_index)
    weights = pd.DataFrame(0.0, index=dates, columns=columns)
    folds: list[dict] = []
    for k, (trs, tre, tes, tee) in enumerate(purged_splits(len(dates), train, test, embargo)):
        train_dates = dates[trs:tre]
        test_dates = dates[tes:tee]
        tr_df = build_dataset(rets, eligible, train_dates)
        te_df = build_dataset(rets, eligible, test_dates, require_label=False)
        if len(tr_df) < min_rows or len(te_df) < 10:
            folds.append({"fold": k, "n_train": int(len(tr_df)), "n_test": int(len(te_df)),
                          "skipped": True})
            continue
        fit_df = tr_df
        n_syn = 0
        if augmenter is not None:
            syn = augmenter(train_dates, seed + 1000 * k)
            if syn is not None and len(syn) > 0 and "y" in syn.columns:
                syn = syn.dropna(subset=["y"])
                target_n = int(round(float(synthetic_ratio) * len(tr_df)))
                if len(syn) > target_n:
                    syn = syn.sample(n=target_n, replace=False, random_state=seed + k)
                fit_df = pd.concat([tr_df, syn[tr_df.columns]], ignore_index=True)
                n_syn = int(len(syn))
        model = fit_model(fit_df, seed=seed)
        pred = predict_df(model, te_df)
        tmp = te_df[["date", "symbol"]].copy()
        tmp["score"] = pred
        sc = tmp.pivot_table(index="date", columns="symbol", values="score", aggfunc="last")
        sc = sc.reindex(index=test_dates)
        if int(score_smooth) > 1:
            sc = sc.rolling(int(score_smooth), min_periods=1).mean()
        w = scores_to_weights(sc).reindex(columns=columns).fillna(0.0)
        weights.loc[test_dates, w.columns] = w.to_numpy()
        folds.append({"fold": k, "n_train": int(len(tr_df)), "n_synth": int(n_syn),
                      "n_test": int(len(te_df)), "skipped": False,
                      "test_start": str(test_dates[0].date()),
                      "test_end": str(test_dates[-1].date())})
    return weights, folds


def evaluate_weights(weights: pd.DataFrame, closes: pd.DataFrame,
                     funding_daily: pd.DataFrame | None, mask: np.ndarray,
                     n_trials: int, cost, mult: float = 1.0) -> dict:
    """Backtest panel complet puis metriques sur le masque OOS (comme run_baselines)."""
    res = run_panel_backtest(weights, closes, cost.scaled(mult), funding_daily=funding_daily)
    r = res["returns"][mask]
    m = summarize_metrics(r, weights=weights[mask] if hasattr(weights, "loc") else None,
                          n_trials=n_trials)
    return m


def backtest_weights(weights: pd.DataFrame, closes: pd.DataFrame,
                     funding_daily: pd.DataFrame | None, cost, mult: float = 1.0) -> dict:
    """Backtest complet (serie de rendements nette) sans masque."""
    return run_panel_backtest(weights, closes, cost.scaled(mult), funding_daily=funding_daily)
