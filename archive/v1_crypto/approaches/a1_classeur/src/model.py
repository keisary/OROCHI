"""Modeles supervises (LightGBM, MLP sklearn) et walk-forward purge pour A1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.walkforward import purged_splits

LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 4,
    "verbose": -1,
}


def lgbm_fit_predict(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame,
                     params: dict | None = None) -> np.ndarray:
    from lightgbm import LGBMRegressor

    p = dict(LGBM_PARAMS if params is None else params)
    model = LGBMRegressor(**p)
    model.fit(Xtr, ytr)
    return np.asarray(model.predict(Xte), dtype=float)


def mlp_fit_predict(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame,
                    hidden=(64, 32), alpha: float = 1e-3, max_iter: int = 150,
                    seed: int = 42) -> np.ndarray:
    from sklearn.impute import SimpleImputer
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=1e-3,
                     max_iter=max_iter, early_stopping=False, random_state=seed),
    )
    pipe.fit(Xtr, ytr)
    return np.asarray(pipe.predict(Xte), dtype=float)


def walkforward_scores(X: pd.DataFrame, y: pd.Series, dates: pd.DatetimeIndex | pd.Index,
                       fit_predict=lgbm_fit_predict,
                       train: int = 365, test: int = 90, embargo: int = 7) -> pd.DataFrame:
    """Scores OOS (DataFrame large ts x symbol) par walk-forward purge.

    X : long (MultiIndex ts, symbol) ; y : Series alignee (NaN = pas de label).
    Les lignes de test ne recoivent un score que si la date est dans une fenetre test.
    """
    dates = pd.DatetimeIndex(dates)
    date_pos = pd.Series(np.arange(len(dates)), index=dates)
    row_pos = date_pos.reindex(X.index.get_level_values(0)).to_numpy()
    yv = y.reindex(X.index).to_numpy(dtype=float)
    cols = list(X.columns)
    scores = pd.DataFrame(np.nan, index=dates, columns=sorted(X.index.get_level_values(1).unique()))
    for tr_s, tr_e, te_s, te_e in purged_splits(len(dates), train, test, embargo):
        tr = (row_pos >= tr_s) & (row_pos < tr_e) & np.isfinite(yv)
        te = (row_pos >= te_s) & (row_pos < te_e)
        if tr.sum() < 100 or te.sum() == 0:
            continue
        pred = fit_predict(X.loc[tr, cols], yv[tr], X.loc[te, cols])
        te_index = X.index[te]
        s = pd.Series(pred, index=pd.MultiIndex.from_arrays(
            [te_index.get_level_values(0), te_index.get_level_values(1)]))
        wide = s.unstack("symbol")
        scores.loc[wide.index, wide.columns] = wide
    return scores
