"""Nested walk-forward : sélection des hyperparamètres DANS la fenêtre train.

Pour chaque fold externe (train 365 j / test 90 j / embargo 7 j) :
  - découpe interne : inner-train [tr_s, tr_s+INNER_TRAIN) puis inner-val
    [tr_s+INNER_TRAIN+purge, tr_e) ;
  - ajuste chaque config LightGBM de la grille sur l'inner-train (labels purgés
    t+H < début inner-val), score AUC sur l'inner-val ;
  - choisit le seuil de probabilité parmi une grille par Sharpe du portefeuille
    (sizing linéaire, sans overlay) sur l'inner-val ;
  - ré-ajuste la meilleure config sur tout le train (purge t+H < test_start) et
    prédit la fenêtre test.

Aucun choix n'est fait sur la fenêtre test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES_V2

BASE_PARAMS: dict = {
    "objective": "binary",
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "n_jobs": 4,
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}

# Grille pré-enregistrée (hyperparamètres LightGBM) — choisie par AUC inner-val.
GRID: list[dict] = [
    {"num_leaves": 7, "min_child_samples": 100, "n_estimators": 300, "learning_rate": 0.05},
    {"num_leaves": 15, "min_child_samples": 100, "n_estimators": 200, "learning_rate": 0.05},
    {"num_leaves": 31, "min_child_samples": 200, "n_estimators": 200, "learning_rate": 0.05},
    {"num_leaves": 15, "min_child_samples": 300, "n_estimators": 300, "learning_rate": 0.03},
]

# Grille de seuils de probabilité évaluée sur l'inner-val.
THRESHOLD_GRID: list[float] = [0.40, 0.50, 0.55, 0.60, 0.65]

INNER_TRAIN = 200
INNER_PURGE = 7
MIN_ROWS = 300


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, params: dict,
                 features: list[str], seeds=(42,)) -> np.ndarray:
    from lightgbm import LGBMClassifier

    X = train[features].to_numpy(dtype=float)
    y = train["label"].to_numpy(dtype=float).astype(int)
    Xte = test[features].to_numpy(dtype=float)
    out = np.zeros(len(test), dtype=float)
    for s in seeds:
        p = dict(BASE_PARAMS)
        p.update(params)
        p["random_state"] = int(s)
        clf = LGBMClassifier(**p)
        clf.fit(X, y)
        out += clf.predict_proba(Xte)[:, 1]
    return out / float(len(seeds))


def train_rows(signals: pd.DataFrame, a: int, b: int, cutoff: int, horizon: int) -> np.ndarray:
    idx = signals["date_idx"].to_numpy()
    return (idx >= a) & (idx < b) & (idx + horizon < cutoff) & signals["label"].notna().to_numpy()


def _inner_sharpe(sig_val: pd.DataFrame, prob: np.ndarray, dates: pd.DatetimeIndex,
                  closes: pd.DataFrame, funding: pd.DataFrame | None,
                  threshold: float, features: list[str]) -> float:
    """Sharpe net (cout 6 bps) du portefeuille filtre sur l'inner-val, sans overlay."""
    from socle.backtest.costs import CostModel
    from socle.backtest.engine import run_panel_backtest
    from socle.backtest.metrics import summarize_metrics

    from .portfolio import PortfolioCfg, base_weights

    cfg = PortfolioCfg(threshold=float(threshold), sizing="lin", cap=None, rebal=1)
    tmp = sig_val.copy()
    tmp["_p"] = prob
    w = base_weights(tmp, pd.Series(prob, index=tmp.index), dates, closes.columns, cfg)
    if float(w.abs().sum().sum()) == 0.0:
        return -1e9
    res = run_panel_backtest(w, closes, CostModel(5.0, 1.0), funding_daily=funding)
    m = summarize_metrics(res["returns"], weights=w, n_trials=1)
    return float(m["sharpe"])


def nested_walk_forward(signals: pd.DataFrame, splits, horizon: int,
                        dates: pd.DatetimeIndex, closes: pd.DataFrame,
                        funding: pd.DataFrame | None,
                        features: list[str] | None = None,
                        grid: list[dict] | None = None,
                        threshold_grid: list[float] | None = None,
                        seeds=(42, 7, 2024),
                        tune_threshold: bool = True,
                        fixed_threshold: float | None = None,
                        fixed_params: dict | None = None,
                        verbose: bool = False) -> tuple[pd.Series, list[dict]]:
    """Probabilités OOS par walk-forward imbriqué + trace des choix par fold."""
    feats = list(FEATURES_V2 if features is None else features)
    grid = list(GRID if grid is None else grid)
    tgrid = list(THRESHOLD_GRID if threshold_grid is None else threshold_grid)

    prob = pd.Series(np.nan, index=signals.index, dtype=float)
    records: list[dict] = []
    sig_idx = signals["date_idx"].to_numpy()

    for fold_id, (tr_s, tr_e, te_s, te_e) in enumerate(splits):
        te_mask = (sig_idx >= te_s) & (sig_idx < te_e)
        if int(te_mask.sum()) == 0:
            continue
        rec = {"fold": fold_id, "tr_s": int(tr_s), "tr_e": int(tr_e), "te_s": int(te_s),
               "te_e": int(te_e)}

        if fixed_params is not None:
            best = dict(fixed_params)
            rec["grid_auc"] = {}
        else:
            inner_tr_end = int(tr_s) + INNER_TRAIN
            inner_val_start = inner_tr_end + INNER_PURGE
            m_tr = train_rows(signals, int(tr_s), inner_tr_end, inner_val_start, horizon)
            m_va = (sig_idx >= inner_val_start) & (sig_idx < int(tr_e)) & signals["label"].notna().to_numpy()
            if int(m_tr.sum()) < MIN_ROWS or int(m_va.sum()) < 50:
                rec["skipped"] = "inner rows insuffisants"
                records.append(rec)
                continue
            tr_df = signals.loc[m_tr]
            va_df = signals.loc[m_va]
            aucs = {}
            best_auc, best = -1.0, None
            for gi, g in enumerate(grid):
                p_va = _fit_predict(tr_df, va_df, g, feats, seeds=(42,))
                a = _auc(va_df["label"].to_numpy(), p_va)
                aucs[str(gi)] = None if not np.isfinite(a) else float(a)
                if np.isfinite(a) and a > best_auc:
                    best_auc, best = float(a), dict(g)
            rec["grid_auc"] = aucs
            rec["best_grid"] = grid.index(best) if best in grid else -1
            if best is None:
                records.append(rec)
                continue

        m_train = train_rows(signals, int(tr_s), int(tr_e), int(te_s), horizon)
        if int(m_train.sum()) < MIN_ROWS:
            rec["skipped"] = "train rows insuffisants"
            records.append(rec)
            continue
        tr_df = signals.loc[m_train]
        te_df = signals.loc[te_mask]

        if tune_threshold and fixed_threshold is None:
            inner_tr_end = int(tr_s) + INNER_TRAIN
            inner_val_start = inner_tr_end + INNER_PURGE
            m_tr = train_rows(signals, int(tr_s), inner_tr_end, inner_val_start, horizon)
            m_va = (sig_idx >= inner_val_start) & (sig_idx < int(tr_e)) & signals["label"].notna().to_numpy()
            if int(m_tr.sum()) >= MIN_ROWS and int(m_va.sum()) >= 50:
                va_df = signals.loc[m_va].copy()
                p_va = _fit_predict(signals.loc[m_tr], va_df, best, feats, seeds=(42,))
                sh = {}
                for thr in tgrid:
                    sh[str(thr)] = _inner_sharpe(va_df, p_va, dates, closes, funding, thr, feats)
                rec["inner_sharpe"] = sh
                best_thr = max(tgrid, key=lambda t: sh[str(t)])
                rec["threshold"] = float(best_thr)
            else:
                rec["threshold"] = float(tgrid[len(tgrid) // 2])
        else:
            rec["threshold"] = float(fixed_threshold if fixed_threshold is not None else 0.55)

        p_te = _fit_predict(tr_df, te_df, best, feats, seeds=seeds)
        prob.loc[te_df.index] = p_te
        rec["params"] = best
        rec["n_train"] = int(len(tr_df))
        rec["n_test"] = int(len(te_df))
        records.append(rec)
        if verbose:
            print(f"fold {fold_id}: tr={tr_s} te={te_s} best={best} thr={rec['threshold']}")

    return prob, records
