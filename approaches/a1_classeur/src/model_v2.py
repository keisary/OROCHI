"""Modeles supervises v2 pour A1 « Le Classeur » (deep-dive).

- LightGBM regularise (n_jobs=1 : le parallelisme interne est pathologique sur cette
  machine, 1.5 s/fit contre 5-34 s avec n_jobs=4) ;
- MLP sklearn (64,32) avec early stopping (le MLP v0 ne convergait pas en 150 iter) ;
- Ridge (baseline lineaire).
Tous prennent ``seed`` et sont donc replicables sur >= 3 seeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LGBM_V2: dict = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
    "reg_lambda": 1.0,
    "n_jobs": 1,
    "verbose": -1,
}

LGBM_GRID_KEYS = ("n_estimators", "learning_rate", "num_leaves", "min_child_samples",
                  "subsample", "subsample_freq", "colsample_bytree", "reg_lambda",
                  "n_jobs", "verbose")


def lgbm_params(overrides: dict | None = None, seed: int = 42) -> dict:
    p = dict(LGBM_V2)
    if overrides:
        p.update({k: v for k, v in overrides.items() if k in LGBM_GRID_KEYS or k != "random_state"})
    p["random_state"] = int(seed)
    p["n_jobs"] = 1
    p["verbose"] = -1
    return p


def lgbm_fit_predict(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame,
                     params: dict | None = None, seed: int = 42) -> np.ndarray:
    from lightgbm import LGBMRegressor

    model = LGBMRegressor(**lgbm_params(params, seed))
    model.fit(Xtr, ytr)
    return np.asarray(model.predict(Xte), dtype=float)


def mlp_fit_predict(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame,
                    hidden: tuple[int, ...] = (64, 32), alpha: float = 1e-3,
                    max_iter: int = 300, seed: int = 42, early_stopping: bool = True) -> np.ndarray:
    from sklearn.impute import SimpleImputer
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=1e-3,
                     max_iter=max_iter, early_stopping=early_stopping,
                     validation_fraction=0.1, n_iter_no_change=10, random_state=int(seed)),
    )
    pipe.fit(Xtr, ytr)
    return np.asarray(pipe.predict(Xte), dtype=float)


def ridge_fit_predict(Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame,
                      alpha: float = 10.0) -> np.ndarray:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
    pipe.fit(Xtr, ytr)
    return np.asarray(pipe.predict(Xte), dtype=float)


def rank_ic(score: np.ndarray, target: np.ndarray) -> float:
    """Spearman cross-sectionnel (rang de Pearson) entre score et cible."""
    m = np.isfinite(score) & np.isfinite(target)
    if m.sum() < 5:
        return float("nan")
    a = pd.Series(score[m]).rank().to_numpy()
    b = pd.Series(target[m]).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
