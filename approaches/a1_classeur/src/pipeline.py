"""Pipeline A1 : preparation des donnees, essais pre-enregistres, selection, verdict."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import (DATA_ROOT, DEV_CUTOFF, build_features, cross_sectional_rank,
                       forward_returns, load_panel, pivot, stack_features)
from .model import lgbm_fit_predict, mlp_fit_predict, walkforward_scores
from .portfolio import PROTO, STRESS, eligibility, evaluate_weights, oos_mask, weights_from_scores

THRESHOLDS = {
    "sharpe_min": 0.8,
    "t_min": 2.0,
    "dsr_min": 0.95,
    "max_drawdown_max": 0.25,
    "sharpe_x2_min": 0.8,
    # References S0 dev-only (2019-09-08 -> 2026-05-31, hold-out exclu, OOS 2086 j)
    "tsmom_30_sharpe": 0.741,
    "tsmom_30_t": 1.77,
    "random_5_5_sharpe": -0.239,
}

# Essais planifies et pre-enregistres AVANT toute evaluation OOS.
TRIALS: list[dict] = [
    {
        "id": "A1-E01", "name": "lgbm_h1_decile", "role": "primary",
        "model": "lgbm", "h": 1, "weight_mode": "decile",
        "hypothese": "LightGBM cross-sectionnel (momentum+vol+volume+funding+age+beta) "
                     "predit le rang du rendement 1 jour et bat tsmom_30 en OOS net.",
        "features": "ret_1/3/7/14/30/60/90, vol_7/30, range, log_qv, qv_z30, "
                    "taker_buy_ratio, log_trades, fund_mean_7/30, fund_z_7, fund_prev, age, beta_btc (20)",
        "modele": "LightGBM regressor (300 arbres, lr 0.03, leaves 15, min_child 100, "
                  "subsample 0.8, colsample 0.8, lambda 1) sur rang cross-sectionnel par date",
        "label": "fwd_ret_1, rang pct cross-sectionnel par date (univers eligible)",
        "poids": "long top decile / short bottom decile, |w|=1, dollar-neutre",
        "metrique": "sharpe_net_oos", "seuil": 0.8,
    },
    {
        "id": "A1-E02", "name": "lgbm_h7_decile", "role": "secondary",
        "model": "lgbm", "h": 7, "weight_mode": "decile",
        "hypothese": "Label 7 jours (moins bruite, overlap gere par embargo 7) ameliore le Sharpe OOS.",
        "features": "identiques A1-E01 (20 features causales)",
        "modele": "LightGBM regressor (memes hyperparametres que A1-E01)",
        "label": "fwd_ret_7, rang pct cross-sectionnel par date (univers eligible)",
        "poids": "long top decile / short bottom decile, |w|=1, dollar-neutre",
        "metrique": "sharpe_net_oos", "seuil": 0.8,
    },
    {
        "id": "A1-E03", "name": "mlp_h7_decile", "role": "secondary",
        "model": "mlp", "h": 7, "weight_mode": "decile",
        "hypothese": "Un MLP (64-32) capte les non-linearites mieux que LightGBM sur label 7 jours.",
        "features": "identiques A1-E01 (20 features causales, imputation mediane + standardisation train)",
        "modele": "sklearn MLPRegressor (64,32), alpha 1e-3, max_iter 150, seed 42",
        "label": "fwd_ret_7, rang pct cross-sectionnel par date (univers eligible)",
        "poids": "long top decile / short bottom decile, |w|=1, dollar-neutre",
        "metrique": "sharpe_net_oos", "seuil": 0.8,
    },
    {
        "id": "A1-E04", "name": "lgbm_h7_score", "role": "secondary",
        "model": "lgbm", "h": 7, "weight_mode": "score",
        "hypothese": "Poids proportionnels au score (au lieu des deciles) reduisent le turnover "
                     "et ameliorent le Sharpe net.",
        "features": "identiques A1-E01 (20 features causales)",
        "modele": "LightGBM regressor (memes hyperparametres que A1-E01), label 7 jours",
        "label": "fwd_ret_7, rang pct cross-sectionnel par date (univers eligible)",
        "poids": "w proportionnel au score demean par date, |w|=1, dollar-neutre",
        "metrique": "sharpe_net_oos", "seuil": 0.8,
    },
]


@dataclass
class Dataset:
    panel: pd.DataFrame
    closes: pd.DataFrame
    funding_w: pd.DataFrame | None
    eligible: pd.DataFrame
    dates: pd.DatetimeIndex
    X: pd.DataFrame
    mask: np.ndarray
    cutoff: str | None
    n_rows: int


def prepare(store_root: str = DATA_ROOT, cutoff: str | None = DEV_CUTOFF,
            top: int = 50, min_history: int = 30) -> Dataset:
    """Charge et tronque le panel, construit features/labels/univers/splits (100% causal)."""
    panel = load_panel(store_root, cutoff=cutoff)
    closes = pivot(panel, "close")
    funding_w = None
    if "funding" in panel.columns:
        funding_w = pivot(panel, "funding", agg="sum")
    elig = eligibility(panel, top=top, min_history=min_history)
    feats = build_features(panel)
    X = stack_features(feats, mask=elig)
    dates = pd.DatetimeIndex(closes.index)
    mask = oos_mask(len(dates))
    return Dataset(panel=panel, closes=closes, funding_w=funding_w, eligible=elig,
                   dates=dates, X=X, mask=mask, cutoff=cutoff, n_rows=int(len(panel)))


def labels_for(ds: Dataset, h: int) -> pd.Series:
    rank = cross_sectional_rank(forward_returns(ds.closes, h), ds.eligible)
    return rank.stack().reindex(ds.X.index)


def scores_for(ds: Dataset, model: str, h: int, seed: int = 42) -> pd.DataFrame:
    y = labels_for(ds, h)
    if model == "lgbm":
        fp = lgbm_fit_predict
    elif model == "mlp":
        fp = mlp_fit_predict
    else:
        raise ValueError(f"modele inconnu: {model}")
    return walkforward_scores(ds.X, y, ds.dates, fit_predict=fp,
                              train=PROTO["train"], test=PROTO["test"],
                              embargo=PROTO["embargo"])


def evaluate_trial(ds: Dataset, trial: dict, scores: pd.DataFrame, n_trials: int) -> dict:
    w = weights_from_scores(scores, ds.eligible, mode=trial["weight_mode"])
    w = w.reindex(index=ds.closes.index, columns=ds.closes.columns).fillna(0.0)
    ev = evaluate_weights(w, ds.closes, ds.funding_w, ds.mask, n_trials=n_trials, mults=STRESS)
    out = {k: v for k, v in ev.items() if k != "returns_oos"}
    out.update({"id": trial["id"], "name": trial["name"], "model": trial["model"],
                "h": int(trial["h"]), "weight_mode": trial["weight_mode"],
                "role": trial.get("role", "secondary")})
    return out


def check_thresholds(m: dict) -> dict[str, bool]:
    """Tous les seuils de COMMON ; GO si et seulement si tout est vrai."""
    s = float(m["sharpe"])
    return {
        "sharpe>=0.8": s >= THRESHOLDS["sharpe_min"],
        "t>=2": float(m["t"]) >= THRESHOLDS["t_min"],
        "dsr>=0.95": float(m["dsr"]) >= THRESHOLDS["dsr_min"],
        "max_dd<0.25": float(m["max_drawdown"]) < THRESHOLDS["max_drawdown_max"],
        "sharpe_x2>=0.8": float(m["sharpe_x2.0"]) >= THRESHOLDS["sharpe_x2_min"],
        "bat_tsmom_30": s > THRESHOLDS["tsmom_30_sharpe"] and float(m["t"]) > THRESHOLDS["tsmom_30_t"],
        "bat_random_5_5": s > THRESHOLDS["random_5_5_sharpe"],
    }


def verdict_for(m: dict) -> tuple[str, dict[str, bool]]:
    checks = check_thresholds(m)
    return ("GO" if all(checks.values()) else "NO-GO"), checks
