"""A3 PPO-PF — évaluation walk-forward purgée : entraînement PPO par fold (train), politique
déterministe sur le test (open→open), métriques du juge (Sharpe annualisé au pas de décision)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a3_ppo_pf.src.data import Steps, fold_steps
from approaches.a3_ppo_pf.src.env import episode_returns
from approaches.a3_ppo_pf.src.ppo import rollout, train_ppo
from socle.config import BARS_PER_YEAR
from socle.metrics import summarize
from socle.walkforward import purged_folds


def policy_weights(actor, steps: Steps) -> np.ndarray:
    ro = rollout(actor, steps, stochastic=False)
    return ro["w"].numpy()


def run_fold(steps: Steps, fold, cfg: dict) -> dict:
    tr = fold_steps(steps, fold.i_train)
    te = fold_steps(steps, fold.i_test)
    actor, hist = train_ppo(tr, cfg, seed=int(cfg["seed"]))
    w = policy_weights(actor, te)
    r1 = episode_returns(w, te, 1.0)
    r2 = episode_returns(w, te, 2.0)
    ppy = int(BARS_PER_YEAR[steps.tf] // steps.stride)
    m = summarize(r1["returns"], r1["turnover"], ppy, n_trials=1)
    m["sharpe_x2"] = summarize(r2["returns"], r2["turnover"], ppy, n_trials=1)["sharpe"]
    m["gross_sharpe"] = summarize(r1["gross"], None, ppy, n_trials=1)["sharpe"]
    m["fees_bps_bar"] = float(r1["cost"].mean() * 1e4)
    m["fold"] = int(fold.i_test[0])
    return {
        "metrics": m,
        "returns": r1["returns"],
        "returns_x2": r2["returns"],
        "turnover": r1["turnover"],
        "gross": r1["gross"],
        "cost": r1["cost"],
        "history": hist,
        "weights": w,
    }


def run_walkforward(steps: Steps, cfg: dict, n_trials: int = 1, max_folds: int | None = None) -> dict:
    folds = purged_folds(pd.DatetimeIndex(steps.dates_all), h=max(steps.horizons))
    if max_folds is not None:
        folds = folds[:max_folds]
    rets, rets2, turns, grosses, costs, per_fold, hist_all = [], [], [], [], [], [], []
    for fold in folds:
        r = run_fold(steps, fold, cfg)
        rets.append(r["returns"])
        rets2.append(r["returns_x2"])
        turns.append(r["turnover"])
        grosses.append(r["gross"])
        costs.append(r["cost"])
        per_fold.append(r["metrics"])
        hist_all.append(r["history"])
    ret = np.concatenate(rets)
    ret2 = np.concatenate(rets2)
    turn = np.concatenate(turns)
    gross = np.concatenate(grosses)
    cost = np.concatenate(costs)
    ppy = int(BARS_PER_YEAR[steps.tf] // steps.stride)
    m = summarize(pd.Series(ret), pd.Series(turn), ppy, n_trials=n_trials)
    m["sharpe_x2"] = summarize(pd.Series(ret2), pd.Series(turn), ppy, n_trials=n_trials)["sharpe"]
    m["vol_ann"] = float(np.std(ret, ddof=1) * np.sqrt(ppy))
    m["gross_sharpe"] = summarize(pd.Series(gross), None, ppy, n_trials=n_trials)["sharpe"]
    m["fees_bps_bar"] = float(np.mean(cost) * 1e4)
    m["n_steps"] = len(ret)
    return {"metrics": m, "folds": per_fold, "history": hist_all, "n_folds": len(folds), "returns": ret}
