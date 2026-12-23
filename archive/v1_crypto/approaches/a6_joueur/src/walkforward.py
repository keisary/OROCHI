"""Walk-forward purge A6 : un agent PPO par fold (train 365 j, embargo 7, test 90 j).

- 3 seeds par fold : la politique de poids du fold = moyenne des poids cibles
  deterministes des 3 agents, renormalisee |w|=1 (dollar-neutre inchange).
- Les fenetres test sont contigues (test commence a train_end + embargo et avance
  de ``test``) ; on assemble les poids OOS puis on passe le tout au moteur du socle
  (cout 6 bps sur le turnover + funding journalier) et a summarize_metrics.
- La derniere date du panel tronque (2026-05-31) est exclue de l'evaluation :
  son rendement t -> t+1 exigerait le close du 2026-06-01 (hold-out, interdit).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits

from .data import COST_BPS, PROTO, Dataset, RISK_AVERSION
from .env import make_fold_tensors, rollout_deterministic, slots_to_full_weights
from .ppo import train_ppo


def _renorm_rows(w: np.ndarray) -> np.ndarray:
    den = np.abs(w).sum(axis=1, keepdims=True)
    return np.where(den > 1e-8, w / np.maximum(den, 1e-8), 0.0)


def run_walkforward(ds: Dataset, seeds=(0, 1, 2), device: str = "cpu",
                    ppo_kwargs: dict | None = None, folds: list | None = None,
                    verbose: bool = True):
    """Entraine les agents fold par fold et retourne (weights [T,N], covered [T], diagnostics)."""
    T, N, F = ds.features.shape
    ppo_kwargs = dict(ppo_kwargs or {})
    splits = list(purged_splits(T, PROTO["train"], PROTO["test"], PROTO["embargo"]))
    if folds is not None:
        splits = [splits[i] for i in folds]
    weights = np.zeros((T, N), dtype=np.float64)
    covered = np.zeros(T, dtype=bool)
    diag = []
    for k, (trs, tre, tes, tee) in enumerate(splits):
        train_fold = make_fold_tensors(ds, trs, tre, device)
        test_fold = make_fold_tensors(ds, tes, tee, device)
        seed_ws, train_means, train_sharpes = [], [], []
        for s in seeds:
            actor, _hist = train_ppo(train_fold, seed=int(s), device=device, n_features=F,
                                     verbose=False, **ppo_kwargs)
            w_test, _rw, _rn, _turn, _si = rollout_deterministic(actor, test_fold)
            w_full = slots_to_full_weights(w_test, test_fold).cpu().numpy().astype(np.float64)
            seed_ws.append(w_full)
            w_tr, _r, r_tr, _t, _si2 = rollout_deterministic(actor, train_fold)
            r = r_tr.cpu().numpy().astype(np.float64)
            train_means.append(float(r.mean()))
            train_sharpes.append(float(r.mean() / (r.std(ddof=1) + 1e-12) * np.sqrt(365.0)))
        ens = _renorm_rows(np.mean(np.stack(seed_ws, axis=0), axis=0))
        weights[tes:tee] = ens
        covered[tes:tee] = True
        rec = {
            "fold": k, "train": [int(trs), int(tre)], "test": [int(tes), int(tee)],
            "test_dates": [test_fold.dates[0], test_fold.dates[-1]],
            "train_mean_rnet_bps": [round(m * 1e4, 3) for m in train_means],
            "train_sharpe_is": [round(x, 3) for x in train_sharpes],
        }
        diag.append(rec)
        if verbose:
            print(f"[fold {k:2d}] train {ds.dates[trs].date()}..{ds.dates[tre-1].date()} "
                  f"test {ds.dates[tes].date()}..{ds.dates[tee-1].date()} "
                  f"train_is_sharpe {np.round(train_sharpes,2)} mean_rnet {np.round(np.array(train_means)*1e4,2)}bps")
    return weights, covered, diag


def frames_from_weights(ds: Dataset, weights: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(weights, index=pd.DatetimeIndex(ds.dates), columns=ds.symbols).astype(float)


def evaluate_oos(ds: Dataset, weights: np.ndarray, covered: np.ndarray,
                 n_trials: int = 1, cost_bps: float = COST_BPS,
                 stress_mult: float = 2.0, risk_aversion: float = RISK_AVERSION) -> dict:
    """Backtest OOS avec le moteur du socle ; exclut la derniere date (hold-out interdit)."""
    T = len(ds.dates)
    eval_idx = np.where(covered)[0]
    eval_idx = eval_idx[eval_idx < T - 1]  # pas de rendement t -> close du 2026-06-01
    if len(eval_idx) == 0:
        raise ValueError("aucune date OOS couverte")
    # frame continue (indices OOS contigus) mais closes incluent le lendemain de la derniere date evaluee
    lo, hi = int(eval_idx.min()), int(eval_idx.max())
    closes = pd.DataFrame(ds.closes[lo:hi + 2], index=pd.DatetimeIndex(ds.dates[lo:hi + 2]),
                          columns=ds.symbols)
    funding = pd.DataFrame(ds.funding[lo:hi + 1], index=pd.DatetimeIndex(ds.dates[lo:hi + 1]),
                           columns=ds.symbols)
    w = pd.DataFrame(weights[lo:hi + 1], index=pd.DatetimeIndex(ds.dates[lo:hi + 1]),
                     columns=ds.symbols)
    mask = pd.Series(False, index=closes.index)
    mask.loc[pd.DatetimeIndex(ds.dates[eval_idx])] = True

    base_cost = CostModel(taker_bps=5.0, slippage_bps=1.0)
    if abs(cost_bps - COST_BPS) > 1e-9:
        base_cost = CostModel(taker_bps=cost_bps * 5.0 / 6.0, slippage_bps=cost_bps / 6.0)
    res = {}
    for tag, mult in (("x1", 1.0), ("x2", stress_mult)):
        rec = run_panel_backtest(w, closes, base_cost.scaled(mult), funding_daily=funding,
                                 n_trials=n_trials)
        r = res_ret = rec["returns"][mask]
        m = summarize_metrics(r, weights=w.reindex(closes.index).fillna(0.0)[mask], n_trials=n_trials)
        res[tag] = m
        res[tag + "_returns"] = r
    out = {
        "n_periods": int(res["x1"]["n_periods"]),
        "dates": [str(ds.dates[lo].date()), str(ds.dates[hi].date())],
        "sharpe_oos": res["x1"]["sharpe"],
        "t": res["x1"]["t_stat"],
        "dsr": res["x1"]["dsr"],
        "max_dd": res["x1"]["max_drawdown"],
        "turnover": res["x1"].get("turnover", 0.0),
        "total_return": res["x1"]["total_return"],
        "sharpe_x2": res["x2"]["sharpe"],
        "t_x2": res["x2"]["t_stat"],
        "max_dd_x2": res["x2"]["max_drawdown"],
    }
    return {"summary": out, "returns_x1": res["x1_returns"], "components": res}


def verdict_from_metrics(summary: dict, n_trials: int) -> tuple[str, dict]:
    """GO si et seulement si tous les seuils de COMMON.md passent.

    References S0 dev-only (2019-09-08 -> 2026-05-31, OOS 2086 j, hold-out exclu) :
    tsmom_30 Sharpe 0.7405 (t 1.77) ; random_5_5 Sharpe -0.2390.
    """
    checks = {
        "sharpe_oos>=0.8": summary["sharpe_oos"] >= 0.8,
        "t>=2": summary["t"] >= 2.0,
        "dsr>=0.95": summary["dsr"] >= 0.95,
        "max_dd<0.25": summary["max_dd"] < 0.25,
        "sharpe_x2>=0.8": summary["sharpe_x2"] >= 0.8,
        "bat_tsmom_30": summary["sharpe_oos"] > 0.7405292566712054,
        "bat_random_5_5": summary["sharpe_oos"] > -0.23901247778106963,
        "n_trials>=1": int(n_trials) >= 1,
    }
    verdict = "GO" if all(checks.values()) else "NO-GO"
    return verdict, checks
