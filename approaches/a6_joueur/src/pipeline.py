"""Pipeline v2 A6 : walk-forward parallele (CPU multi-process), nested tuning inner,
overlay vol targeting causal, evaluation detaillee (sous-periodes, decomposition, seeds).

Tout est causal : le vol targeting n'utilise que les rendements passes de la strategie
(warmup = fin du train, puis jours de test anterieurs) ; le tuning inner n'utilise que
des donnees de la fenetre train de chaque fold (270 j train / 7 j embargo / 87 j val).
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import torch

from socle.backtest.costs import CostModel
from socle.backtest.metrics import max_drawdown, sharpe, summarize_metrics, t_stat, turnover as turnover_metric
from socle.backtest.walkforward import purged_splits

from . import data as D
from .env import make_fold_tensors, rollout_deterministic, slots_to_full_weights
from .ppo import DEFAULTS, ENV_KEYS, train_ppo

PROTO = D.PROTO
INNER_TRAIN = 270
INNER_EMBARGO = 7
INNER_VAL = 87  # 270 + 7 + 87 = 364 < 365 : les labels restent dans la fenetre train


def _env_kwargs(ppo_kwargs: dict) -> dict:
    return {k: ppo_kwargs.get(k, DEFAULTS[k]) for k in ENV_KEYS}


def renorm_rows(w: np.ndarray) -> np.ndarray:
    den = np.abs(w).sum(axis=1, keepdims=True)
    return np.where(den > 1e-8, w / np.maximum(den, 1e-8), 0.0)


def apply_vol_target(w_full: np.ndarray, ret_next: np.ndarray, funding: np.ndarray,
                     warmup_returns: np.ndarray, target: float = 0.10, lookback: int = 30,
                     cap: float = 2.0, floor: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Vol targeting causal sur poids pleins [T, N].

    - rendements non levier r_t = sum(w_t * ret_next_t) - fees(turnover) - funding ;
    - sigma_t = std des ``lookback`` derniers r (warmup + jours anterieurs) * sqrt(365) ;
    - levier_t = clip(target / sigma_t, floor, cap) ; poids finaux = levier_t * w_t.
    """
    w = np.asarray(w_full, dtype=np.float64)
    T, N = w.shape
    gross = (w * ret_next).sum(axis=1)
    dw = np.diff(w, axis=0, prepend=np.zeros((1, N)))
    fees = np.abs(dw).sum(axis=1) * 6.0 / 1e4
    fcost = (w * funding).sum(axis=1)
    r = gross - fees - fcost
    warm = np.asarray(warmup_returns, dtype=np.float64).ravel()
    allr = np.concatenate([warm, r])
    off = len(warm)
    lev = np.ones(T)
    for t in range(T):
        lo = max(0, off + t - int(lookback))
        hi = off + t
        if hi - lo >= 10:
            s = float(allr[lo:hi].std(ddof=1) * np.sqrt(365.0))
            if np.isfinite(s) and s > 1e-6:
                lev[t] = float(np.clip(target / s, floor, cap))
    return w * lev[:, None], lev


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------
_W = {}


def _worker_init(feature_set: str):
    torch.set_num_threads(1)
    _W["ds"] = D.build_dataset(D.load_panel(), feature_set=feature_set)


def _net_returns_from_weights(w_full: np.ndarray, ret_next: np.ndarray, funding: np.ndarray) -> np.ndarray:
    gross = (w_full * ret_next).sum(axis=1)
    dw = np.diff(w_full, axis=0, prepend=np.zeros((1, w_full.shape[1])))
    fees = np.abs(dw).sum(axis=1) * 6.0 / 1e4
    fcost = (w_full * funding).sum(axis=1)
    return gross - fees - fcost


def _inner_task(task):
    """Tune inner : train 270 j -> val 87 j (dans la fenetre train du fold)."""
    k, seed, ppo_kwargs, overlay = task
    ds = _W["ds"]
    T, N, F = ds.features.shape
    splits = list(purged_splits(T, PROTO["train"], PROTO["test"], PROTO["embargo"]))
    trs, tre, tes, tee = splits[k]
    tr_end = trs + INNER_TRAIN
    va_start = tr_end + INNER_EMBARGO
    va_end = va_start + INNER_VAL
    train_fold = make_fold_tensors(ds, trs, tr_end, "cpu")
    val_fold = make_fold_tensors(ds, va_start, va_end, "cpu")
    actor, _ = train_ppo(train_fold, seed=int(seed), device="cpu", n_features=F, verbose=False, **ppo_kwargs)
    ek = _env_kwargs(ppo_kwargs)
    w_val, _rw, r_val, turn_val, _si = rollout_deterministic(actor, val_fold, **ek)
    w_val_full = slots_to_full_weights(w_val, val_fold).numpy().astype(np.float64)
    r_net = r_val.numpy().astype(np.float64)
    w_out = w_val_full
    r_out = r_net
    if overlay and overlay.get("vt_target"):
        # warmup : derniers jours du train inner (meme acteur)
        w_tr, _r2, r_tr, _t2, _si2 = rollout_deterministic(actor, train_fold, **ek)
        warm = r_tr.numpy().astype(np.float64)[-60:]
        w_out, lev = apply_vol_target(w_val_full, ds.ret_next[va_start:va_end], ds.funding[va_start:va_end],
                                      warm, target=overlay["vt_target"], lookback=overlay.get("vt_lookback", 30),
                                      cap=overlay.get("vt_cap", 2.0), floor=overlay.get("vt_floor", 0.2))
        r_out = _net_returns_from_weights(w_out, ds.ret_next[va_start:va_end], ds.funding[va_start:va_end])
    return {
        "k": int(k), "seed": int(seed), "r_raw": r_net, "r_out": r_out,
        "turn_raw": float(turn_val.numpy().mean()),
        "turn_out": float(np.abs(np.diff(w_out, axis=0, prepend=np.zeros((1, N)))).sum(axis=1).mean()),
        "dates": list(val_fold.dates),
    }


def _final_task(task):
    """Fold final : train 365 j (toute la fenetre train) -> rollout deterministe test 90 j."""
    k, seed, ppo_kwargs, overlay = task
    ds = _W["ds"]
    T, N, F = ds.features.shape
    splits = list(purged_splits(T, PROTO["train"], PROTO["test"], PROTO["embargo"]))
    trs, tre, tes, tee = splits[k]
    train_fold = make_fold_tensors(ds, trs, tre, "cpu")
    test_fold = make_fold_tensors(ds, tes, tee, "cpu")
    actor, hist = train_ppo(train_fold, seed=int(seed), device="cpu", n_features=F, verbose=False, **ppo_kwargs)
    ek = _env_kwargs(ppo_kwargs)
    w_test, _rw, r_test, t_test, _si = rollout_deterministic(actor, test_fold, **ek)
    w_test_full = slots_to_full_weights(w_test, test_fold).numpy().astype(np.float64)
    w_tr, _r2, r_tr, _t2, _si2 = rollout_deterministic(actor, train_fold, **ek)
    r_tr = r_tr.numpy().astype(np.float64)
    r_train_sharpe = float(r_tr.mean() / (r_tr.std(ddof=1) + 1e-12) * np.sqrt(365.0))
    w_out = w_test_full
    if overlay and overlay.get("vt_target"):
        w_out, _lev = apply_vol_target(w_test_full, ds.ret_next[tes:tee], ds.funding[tes:tee],
                                       r_tr[-60:], target=overlay["vt_target"], lookback=overlay.get("vt_lookback", 30),
                                       cap=overlay.get("vt_cap", 2.0), floor=overlay.get("vt_floor", 0.2))
    return {
        "k": int(k), "seed": int(seed), "w": w_out.astype(np.float32),
        "w_raw": w_test_full.astype(np.float32),
        "warmup": r_tr[-60:].astype(np.float32),
        "train_sharpe_is": r_train_sharpe,
        "train_mean_rnet": float(r_tr.mean()),
    }


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------
def run_inner_grid(feature_set: str, configs: list[dict], folds: list[int], seeds: tuple[int, ...],
                   workers: int = 12, verbose: bool = True) -> list[dict]:
    """Evalue une grille de configs en validation interne (nested). Retourne par config les
    rendements concatenes (val) et metriques : Sharpe pooled, Sharpe moyen par fold, turnover."""
    ctx = mp.get_context("spawn")
    tasks = []
    for ci, cfg in enumerate(configs):
        for k in folds:
            for s in seeds:
                tasks.append((ci, k, s, cfg["ppo_kwargs"], cfg.get("overlay")))
    t0 = time.time()
    results = [{"id": cfg["id"], "ppo_kwargs": cfg["ppo_kwargs"], "overlay": cfg.get("overlay")} for cfg in configs]
    per = {ci: [] for ci in range(len(configs))}
    with ctx.Pool(processes=workers, initializer=_worker_init, initargs=(feature_set,)) as pool:
        for idx, res in enumerate(pool.imap_unordered(_inner_task_ci, tasks, chunksize=1)):
            ci = res["ci"]
            per[ci].append(res)
            if verbose and idx % max(1, len(tasks) // 10) == 0:
                print(f"[inner] {idx + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    for ci, cfg in enumerate(configs):
        rows = per[ci]
        r_raw = np.concatenate([r["r_raw"] for r in rows]) if rows else np.array([])
        r_out = np.concatenate([r["r_out"] for r in rows]) if rows else np.array([])
        # Sharpe par fold (moyenne des folds), puis pooled
        sh_fold_raw, sh_fold_out = [], []
        by_k = {}
        for r in rows:
            by_k.setdefault(r["k"], []).append(r)
        fold_sh = []
        for k in sorted(by_k):
            lst = by_k[k]
            rr = np.concatenate([x["r_raw"] for x in lst])
            ro = np.concatenate([x["r_out"] for x in lst])
            sh_fold_raw.append(sharpe(rr))
            sh_fold_out.append(sharpe(ro))
            fold_sh.append([int(k), round(float(sharpe(ro)), 3)])
        results[ci].update({
            "val_sharpe_pooled_raw": float(sharpe(r_raw)),
            "val_sharpe_pooled": float(sharpe(r_out)),
            "val_t_pooled": float(t_stat(r_out)),
            "val_sharpe_fold_mean": float(np.mean(sh_fold_out)) if sh_fold_out else 0.0,
            "val_sharpe_fold_med": float(np.median(sh_fold_out)) if sh_fold_out else 0.0,
            "val_sharpe_fold_min": float(np.min(sh_fold_out)) if sh_fold_out else 0.0,
            "val_sharpe_fold_max": float(np.max(sh_fold_out)) if sh_fold_out else 0.0,
            "val_sharpe_fold_pos": int(np.sum(np.array(sh_fold_out) > 0)) if sh_fold_out else 0,
            "val_turnover": float(np.mean([r["turn_out"] for r in rows])) if rows else 0.0,
            "val_mean_rnet_bps": float(r_out.mean() * 1e4) if len(r_out) else 0.0,
            "val_maxdd_pooled": float(max_drawdown(np.cumprod(1.0 + r_out))) if len(r_out) else 0.0,
            "val_maxdd_pooled_raw": float(max_drawdown(np.cumprod(1.0 + r_raw))) if len(r_raw) else 0.0,
            "val_fold_sharpes": fold_sh,
            "n_folds": len(by_k), "n_tasks": len(rows),
        })
        if verbose:
            print(f"[inner] {cfg['id']:>10s} pooled {results[ci]['val_sharpe_pooled']:6.3f} "
                  f"(raw {results[ci]['val_sharpe_pooled_raw']:6.3f}) fold_mean {results[ci]['val_sharpe_fold_mean']:6.3f} "
                  f"med {results[ci]['val_sharpe_fold_med']:6.3f} pos {results[ci]['val_sharpe_fold_pos']}/{len(by_k)} "
                  f"turn {results[ci]['val_turnover']:.3f}", flush=True)
    return results


def _inner_task_ci(task):
    ci, k, seed, ppo_kwargs, overlay = task
    out = _inner_task((k, seed, ppo_kwargs, overlay))
    out["ci"] = ci
    return out


def run_walkforward_v2(ds, ppo_kwargs: dict, seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
                       folds: list[int] | None = None, workers: int = 12,
                       overlay: dict | None = None, verbose: bool = True,
                       feature_set: str = "v2"):
    """Walk-forward v2 parallele. Retourne (weights [T,N], covered [T], seed_weights [S,T,N], diag)."""
    T, N, F = ds.features.shape
    splits = list(purged_splits(T, PROTO["train"], PROTO["test"], PROTO["embargo"]))
    if folds is not None:
        fold_ids = list(folds)
    else:
        fold_ids = list(range(len(splits)))
    ppo_kwargs = dict(ppo_kwargs)
    ctx = mp.get_context("spawn")
    tasks = [(k, s, ppo_kwargs, overlay) for k in fold_ids for s in seeds]
    t0 = time.time()
    by_fold = {}
    with ctx.Pool(processes=workers, initializer=_worker_init, initargs=(feature_set,)) as pool:
        for idx, res in enumerate(pool.imap_unordered(_final_task, tasks, chunksize=1)):
            by_fold.setdefault(res["k"], {})[res["seed"]] = res
            if verbose and (idx + 1) % max(1, len(tasks) // 8) == 0:
                print(f"[wf] {idx + 1}/{len(tasks)} folds_termines={len(by_fold)} ({time.time() - t0:.0f}s)", flush=True)
    weights = np.zeros((T, N), dtype=np.float64)
    raw_weights = np.zeros((T, N), dtype=np.float64)
    covered = np.zeros(T, dtype=bool)
    seed_weights = np.zeros((len(seeds), T, N), dtype=np.float64)
    diag = []
    for k in sorted(by_fold):
        trs, tre, tes, tee = splits[k]
        seed_res = by_fold[k]
        seed_list = []
        for s in seeds:
            if s not in seed_res:
                continue
            w = seed_res[s]["w"].astype(np.float64)
            seed_weights[seeds.index(s), tes:tee] = w
            seed_list.append(w)
        ens = renorm_rows(np.mean(np.stack(seed_list, axis=0), axis=0))
        weights[tes:tee] = ens
        raw_weights[tes:tee] = renorm_rows(np.mean(
            [seed_res[s]["w_raw"].astype(np.float64) for s in seeds if s in seed_res], axis=0))
        covered[tes:tee] = True
        diag.append({
            "fold": k, "train": [int(trs), int(tre)], "test": [int(tes), int(tee)],
            "test_dates": [str(ds.dates[tes].date()), str(ds.dates[tee - 1].date())],
            "train_sharpe_is": [round(float(seed_res[s]["train_sharpe_is"]), 3) for s in seeds if s in seed_res],
            "train_mean_rnet_bps": [round(float(seed_res[s]["train_mean_rnet"]) * 1e4, 3) for s in seeds if s in seed_res],
        })
        if verbose:
            print(f"[wf] fold {k:2d} test {ds.dates[tes].date()}..{ds.dates[tee - 1].date()} "
                  f"IS_sharpe {np.round([seed_res[s]['train_sharpe_is'] for s in seeds if s in seed_res], 2)}", flush=True)
    return weights, covered, seed_weights, raw_weights, diag


def _subperiod_metrics(r: pd.Series) -> dict:
    out = {}
    bounds = {
        "S1_2020-09_2022-06": ("2020-09-14", "2022-06-30"),
        "S2_2022-07_2024-06": ("2022-07-01", "2024-06-30"),
        "S3_2024-07_2026-05": ("2024-07-01", "2026-05-30"),
    }
    for name, (a, b) in bounds.items():
        try:
            x = r.loc[a:b]
        except Exception:
            x = r.iloc[0:0]
        if len(x) < 2:
            out[name] = {"n": int(len(x)), "sharpe": float("nan")}
        else:
            out[name] = {"n": int(len(x)), "sharpe": float(sharpe(x)), "t": float(t_stat(x)),
                         "total": float((1 + x).prod() - 1),
                         "max_dd": float(max_drawdown((1 + x).cumprod()))}
    return out


def evaluate_oos_v2(ds, weights: np.ndarray, covered: np.ndarray, n_trials: int,
                    seed_weights: np.ndarray | None = None, raw_weights: np.ndarray | None = None,
                    cost_bps: float = D.COST_BPS, stress_mult: float = 2.0) -> dict:
    """Backtest OOS detaille : x1, x2, sous-periodes, annees, decomposition gross/frais/funding,
    dispersion inter-seeds. Exclut la derniere date (pas de rendement vers le hold-out)."""
    T = len(ds.dates)
    eval_idx = np.where(covered)[0]
    eval_idx = eval_idx[eval_idx < T - 1]
    if len(eval_idx) == 0:
        raise ValueError("aucune date OOS couverte")
    lo, hi = int(eval_idx.min()), int(eval_idx.max())
    dates_full = pd.DatetimeIndex(ds.dates[lo:hi + 2])
    close = pd.DataFrame(ds.closes[lo:hi + 2], index=dates_full, columns=ds.symbols)
    funding = pd.DataFrame(ds.funding[lo:hi + 1], index=pd.DatetimeIndex(ds.dates[lo:hi + 1]), columns=ds.symbols)
    rets = close.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    n_eval = len(eval_idx)  # contiguous window length (covered contiguous)

    def bt(w_arr: np.ndarray, mult: float = 1.0):
        w = pd.DataFrame(w_arr[lo:hi + 1], index=pd.DatetimeIndex(ds.dates[lo:hi + 1]), columns=ds.symbols).fillna(0.0)
        w = w.reindex(close.index).fillna(0.0)
        gross = (w * rets).sum(axis=1)
        dW = w.diff()
        if len(dW):
            dW.iloc[0] = w.iloc[0]
        turn = dW.abs().sum(axis=1)
        fees = turn * (cost_bps / 1e4) * mult
        fcost = (w * funding.reindex_like(w).fillna(0.0)).sum(axis=1)
        net = (gross - fees - fcost).fillna(0.0)
        return w, gross, fees, fcost, turn, net

    def summary_of(w_full: np.ndarray, mult: float, n_trials_: int):
        w, gross, fees, fcost, turn, net = bt(w_full, mult)
        idx = pd.DatetimeIndex(ds.dates[eval_idx])
        w_ev = w.loc[idx]
        net_ev = net.loc[idx]
        m = summarize_metrics(net_ev, weights=w_ev, n_trials=n_trials_)
        return m, w, gross, fees, fcost, turn, net, net_ev

    m1, w1, gross1, fees1, fcost1, turn1, net1, net_ev1 = summary_of(weights, 1.0, n_trials)
    m2, *_ = summary_of(weights, stress_mult, n_trials)
    net_ev1 = net_ev1.copy()
    R = net_ev1
    out = {
        "n_periods": int(m1["n_periods"]),
        "dates": [str(ds.dates[lo].date()), str(ds.dates[hi].date())],
        "sharpe_oos": m1["sharpe"], "t": m1["t_stat"], "dsr": m1["dsr"],
        "max_dd": m1["max_drawdown"], "turnover": m1["turnover"], "total_return": m1["total_return"],
        "sharpe_x2": m2["sharpe"], "t_x2": m2["t_stat"], "max_dd_x2": m2["max_drawdown"],
        "total_return_x2": m2["total_return"],
        "mean_daily_bps": float(net_ev1.mean() * 1e4),
        "vol_ann": float(net_ev1.std(ddof=1) * np.sqrt(365)),
        "subperiods": _subperiod_metrics(net_ev1),
        "yearly": {str(y): {"n": int((net_ev1.index.year == y).sum()),
                            "sharpe": float(sharpe(net_ev1[net_ev1.index.year == y])),
                            "total": float((1 + net_ev1[net_ev1.index.year == y]).prod() - 1)}
                   for y in sorted(set(net_ev1.index.year))},
    }
    # decomposition gross/frais/funding sur la meme fenetre
    idx_eval = pd.DatetimeIndex(ds.dates[eval_idx])
    out["decomposition_bps_day"] = {
        "gross": float(gross1.loc[idx_eval].mean() * 1e4),
        "fees": float(fees1.loc[idx_eval].mean() * 1e4),
        "funding": float(fcost1.loc[idx_eval].mean() * 1e4),
        "net": float(net_ev1.mean() * 1e4),
        "sharpe_gross": float(sharpe(gross1.loc[idx_eval])),
    }
    if raw_weights is not None:
        mr, wr, gr, fr, fcr, tr, netr, net_evr = summary_of(raw_weights, 1.0, n_trials)
        out["raw_no_overlay"] = {"sharpe": mr["sharpe"], "t": mr["t_stat"], "max_dd": mr["max_drawdown"],
                                 "turnover": mr["turnover"], "sharpe_x2": summary_of(raw_weights, stress_mult, n_trials)[0]["sharpe"]}
    if seed_weights is not None:
        disp = []
        for si in range(seed_weights.shape[0]):
            ms, *_ = summary_of(seed_weights[si], 1.0, n_trials)
            disp.append({"seed": si, "sharpe": ms["sharpe"], "t": ms["t_stat"], "max_dd": ms["max_drawdown"],
                         "turnover": ms["turnover"], "total_return": ms["total_return"]})
        out["seed_dispersion"] = disp
        shs = np.array([x["sharpe"] for x in disp])
        out["seed_dispersion_summary"] = {"min": float(shs.min()), "median": float(np.median(shs)),
                                          "max": float(shs.max()), "mean": float(shs.mean()), "std": float(shs.std(ddof=1)) if len(shs) > 1 else 0.0}
    return {"summary": out, "returns": net_ev1}


def verdict_checks(summary: dict) -> tuple[str, dict]:
    sub = summary.get("subperiods", {})
    n_pos = sum(1 for v in sub.values() if np.isfinite(v.get("sharpe", float("nan"))) and v["sharpe"] > 0)
    checks = {
        "sharpe_oos>=0.8": summary["sharpe_oos"] >= 0.8,
        "t>=2": summary["t"] >= 2.0,
        "dsr>=0.95": summary["dsr"] >= 0.95,
        "max_dd<0.25": summary["max_dd"] < 0.25,
        "sharpe_x2>=0.8": summary["sharpe_x2"] >= 0.8,
        "turnover<=1.0": summary["turnover"] <= 1.0,
        "bat_tsmom_30": summary["sharpe_oos"] > 0.7405292566712054,
        "bat_random_5_5": summary["sharpe_oos"] > -0.23901247778106963,
        "subperiods>=2_positives": n_pos >= 2,
        "n_trials>=1": True,
    }
    verdict = "GO" if all(checks.values()) else "NO-GO"
    return verdict, checks
