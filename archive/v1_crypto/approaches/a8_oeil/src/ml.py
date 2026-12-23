"""A8 — variante ML (LightGBM) cross-sectionnelle, entrainee par fold walk-forward purge."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.walkforward import purged_splits

from .features import FEATURE_COLS
from .signal import quantile_weights, smooth_weights

DEFAULT_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "n_estimators": 200,
    "num_leaves": 15,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 2,
    "verbose": -1,
}


def _design(frames: dict[str, pd.DataFrame], dates: pd.DatetimeIndex,
            symbols: list[str], cols: list[str]) -> np.ndarray:
    """Matrice (T, S, F) avec NaN conserves."""
    T, S, F = len(dates), len(symbols), len(cols)
    out = np.full((T, S, F), np.nan, dtype=np.float64)
    for j, c in enumerate(cols):
        f = frames[c].reindex(index=dates, columns=symbols)
        out[:, :, j] = f.to_numpy(dtype=np.float64)
    return out


def ml_fold_weights(frames: dict[str, pd.DataFrame], closes: pd.DataFrame,
                    train: int = 365, test: int = 90, embargo: int = 7,
                    frac: float = 0.2, smooth: int = 5, min_names: int = 10,
                    max_side: int = 8, cols: list[str] | None = None,
                    params: dict | None = None, seed: int = 42) -> pd.DataFrame:
    """Poids top/bottom quantile d'un LightGBM re-entraine a chaque fold.

    Cible : rendement next-day cross-sectionnellement demeane (winsorise +-4 ecarts-types).
    Un modele par fold, entraine uniquement sur les jours du train (purge/embargo respectes),
    predit sur les jours du test. Les jours hors OOS restent a poids nul.
    """
    import lightgbm as lgb  # noqa: PLC0415

    full_dates = pd.DatetimeIndex(closes.index)
    symbols = list(closes.columns)
    cols = list(FEATURE_COLS if cols is None else cols)
    X = _design(frames, full_dates, symbols, cols)
    rets = closes.pct_change().shift(-1)
    xs = rets.sub(rets.mean(axis=1), axis=0)
    sd = xs.std(axis=1).replace(0.0, np.nan)
    y = xs.div(sd, axis=0).clip(-4.0, 4.0).to_numpy(dtype=np.float64)
    T, S, _ = X.shape
    p = dict(DEFAULT_PARAMS if params is None else params)
    p["random_state"] = int(p.get("random_state", seed))

    weights = pd.DataFrame(0.0, index=full_dates, columns=symbols)
    for tr_start, tr_end, te_start, te_end in purged_splits(T, train, test, embargo):
        # derniere ligne d'entrainement : label dispo dans le train seulement
        last_tr = max(tr_start, tr_end - 1)
        if last_tr <= tr_start:
            continue
        x_tr = X[tr_start:last_tr].reshape(-1, len(cols))
        y_tr = y[tr_start:last_tr].reshape(-1)
        ok = np.isfinite(y_tr) & np.isfinite(x_tr).all(axis=1)
        if ok.sum() < 200:
            continue
        model = lgb.LGBMRegressor(**p)
        model.fit(x_tr[ok], y_tr[ok])
        x_te = X[te_start:te_end].reshape(-1, len(cols))
        pred = model.predict(x_te).reshape(te_end - te_start, S)
        score = pd.DataFrame(pred, index=full_dates[te_start:te_end], columns=symbols)
        # les lignes avec features manquantes pour tous les noms sont inactives
        w = quantile_weights(score, frac=frac, min_names=min_names, max_side=max_side)
        weights.iloc[te_start:te_end] = w.to_numpy()
    if smooth > 1:
        weights = smooth_weights(weights, smooth)
    return weights
