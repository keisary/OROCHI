"""Pipeline v2 A1 « Le Classeur » — dataset enrichi, scoring (nested / seeds), evaluation.

Le juge est inchange : univers top-50 (regle de tools/run_baselines.py), couts 5+1 bps
sur le turnover + funding, walk-forward purge 365/90/7, DEV <= 2026-05-31, metriques
``socle.backtest.metrics``. Tout le reste (features, poids, overlay, modele) est v2.

Chaque essai est decrit dans ``TRIALS_V2`` (config canonique) et doit avoir ete
pre-enregistre dans trials.jsonl AVANT le run (cf. preregister_v2.py) ; ``run.py``
verifie que la config pre-enregistree est identique a la config codee.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import max_drawdown, sharpe, t_stat
from socle.backtest.walkforward import purged_splits

from .features import (DATA_ROOT, DEV_CUTOFF, build_features, cross_sectional_rank,
                       forward_returns, load_panel, pivot, stack_features)
from .features_v2 import (ALL_BASE, GROUPS, REGIME, build_feature_set,
                          cumulative_future_funding)
from .model import walkforward_scores
from .model_v2 import lgbm_fit_predict, mlp_fit_predict, rank_ic, ridge_fit_predict
from .portfolio import PROTO, STRESS, eligibility, evaluate_weights, oos_mask
from .portfolio_v2 import PortSpec, build_weights

HERE = Path(__file__).resolve().parents[1]
CACHE = HERE / "cache"
CUTOFF = DEV_CUTOFF
SUBPERIODS = [("s1_2020-09_2022-06", "2020-09-14", "2022-06-30"),
              ("s2_2022-07_2024-06", "2022-07-01", "2024-06-30"),
              ("s3_2024-07_2026-05", "2024-07-01", "2026-05-31")]
# Criterion interne du nested tuning : portefeuille "signal" sans overlay de risque
# (le Sharpe est invariant a l'echelle ; le vol targeting n'apporte rien au choix).
INNER_PORT = PortSpec(mode="rank", rebalance=5, cap=0.05, vol_target=None, beta_neutral=False)
NESTED_GRID = [
    {"h": 5, "params": {"num_leaves": 15}},
    {"h": 7, "params": {"num_leaves": 15}},
    {"h": 5, "params": {"num_leaves": 31}},
    {"h": 7, "params": {"num_leaves": 31}},
]
INNER_VAL_DAYS = 180


# ----------------------------------------------------------------------------- dataset
@dataclass
class DatasetV2:
    panel: pd.DataFrame
    closes: pd.DataFrame
    funding_w: pd.DataFrame | None
    eligible: pd.DataFrame
    dates: pd.DatetimeIndex
    mask: np.ndarray
    n_rows: int
    X: pd.DataFrame
    X_v0: pd.DataFrame
    beta: pd.DataFrame
    cutoff: str | None
    fund7: pd.DataFrame | None = None
    _labels: dict = field(default_factory=dict)
    _label_arrays: dict = field(default_factory=dict)


def prepare_v2(store_root: str = DATA_ROOT, cutoff: str | None = CUTOFF, top: int = 50,
               min_history: int = 30) -> DatasetV2:
    panel = load_panel(store_root, cutoff=cutoff)
    return make_dataset(panel, cutoff=cutoff, top=top, min_history=min_history)


def make_dataset(panel: pd.DataFrame, cutoff: str | None = CUTOFF, top: int = 50,
                 min_history: int = 30) -> DatasetV2:
    """Construit le DatasetV2 depuis un panel deja charge (testable sur panel synthetique)."""
    closes = pivot(panel, "close")
    funding_w = None
    if "funding" in panel.columns:
        funding_w = pivot(panel, "funding", agg="sum")
    elig = eligibility(panel, top=top, min_history=min_history)
    feats_v2 = build_feature_set(panel, elig, which=("raw", "cs"))
    X = stack_features(feats_v2, mask=elig)
    feats_v0 = build_features(panel)
    X_v0 = stack_features(feats_v0, mask=elig).reindex(X.index)
    dates = pd.DatetimeIndex(closes.index)
    mask = oos_mask(len(dates))
    return DatasetV2(panel=panel, closes=closes, funding_w=funding_w, eligible=elig,
                     dates=dates, mask=mask, n_rows=int(len(panel)), X=X, X_v0=X_v0,
                     beta=feats_v2["beta_btc"], cutoff=cutoff, fund7=fund7)


def label_matrix(ds: DatasetV2, h: int, net: bool = False) -> pd.DataFrame:
    """Rang cross-sectionnel pct (0..1) du rendement futur h (net du funding si net)."""
    fwd = forward_returns(ds.closes, int(h))
    if net:
        cum = cumulative_future_funding(ds.panel, int(h))
        if cum is not None:
            fwd = fwd - cum.reindex(index=fwd.index, columns=fwd.columns).fillna(0.0)
    return cross_sectional_rank(fwd, ds.eligible)


def label_array(ds: DatasetV2, h: int, net: bool = False, key: str = "v2") -> np.ndarray:
    k = (int(h), bool(net), key)
    if k not in ds._label_arrays:
        if (int(h), bool(net)) not in ds._labels:
            ds._labels[(int(h), bool(net))] = label_matrix(ds, int(h), bool(net))
        m = ds._labels[(int(h), bool(net))]
        X = ds.X if key == "v2" else ds.X_v0
        ds._label_arrays[k] = m.stack().reindex(X.index).to_numpy(dtype=float)
    return ds._label_arrays[k]


def columns_for(ds: DatasetV2, feat_set: str) -> tuple[pd.DataFrame, list[str]]:
    """Retourne (matrice X, colonnes) pour un jeu de features nomme."""
    if feat_set == "v0":
        return ds.X_v0, list(ds.X_v0.columns)
    if feat_set == "v2":
        return ds.X, list(ds.X.columns)
    if feat_set == "v2_cs":
        cols = [c for c in ds.X.columns if c.startswith("cs_") or c in REGIME]
        return ds.X, cols
    if feat_set == "v2_raw":
        cols = [c for c in ds.X.columns if not c.startswith("cs_")]
        return ds.X, cols
    if feat_set.startswith("drop_"):
        drop: set[str] = set()
        for g in feat_set[len("drop_"):].split("+"):
            drop.update(GROUPS[g])
            drop.update("cs_" + n for n in GROUPS[g])
        cols = [c for c in ds.X.columns if c not in drop]
        return ds.X, cols
    if feat_set.startswith("only_"):
        keep: set[str] = set()
        for g in feat_set[len("only_"):].split("+"):
            keep.update(GROUPS.get(g, [g]))
            keep.update("cs_" + n for n in GROUPS.get(g, [g]))
        cols = [c for c in ds.X.columns if c in keep or c in REGIME]
        return ds.X, cols
    raise ValueError(f"feat_set inconnu: {feat_set}")


# ----------------------------------------------------------------------------- scoring
def _params_key(params: dict | None) -> str:
    s = json.dumps(params or {}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:8]


def scores_cache_key(ds_or_cutoff, cfg: dict, seed: int) -> str:
    cut = getattr(ds_or_cutoff, "cutoff", ds_or_cutoff)
    ctag = str(cut).replace("-", "")[:8] if cut else "nocut"
    if cfg["model"] == "nested":
        gh = hashlib.sha1(json.dumps(cfg["nested"]["grid"], sort_keys=True).encode()).hexdigest()[:8]
        return f"sc_nested_{gh}_{cfg['feat_set']}_seed{seed}_c{ctag}_v1"
    if cfg["model"] == "mlp":
        p = {"alpha": cfg.get("alpha", 1e-3), "hidden": cfg.get("hidden", [64, 32]),
             "max_iter": cfg.get("max_iter", 300)}
    elif cfg["model"] == "ridge":
        p = {"alpha": cfg.get("alpha", 10.0)}
    else:
        p = cfg.get("params") or {}
    return (f"sc_{cfg['model']}_{cfg['feat_set']}_h{cfg['h']}_net{int(bool(cfg.get('net_label')))}_"
            f"{_params_key(p)}_seed{seed}_c{ctag}_v1")


def _fit_factory(cfg: dict, seed: int):
    if cfg["model"] == "lgbm":
        params = cfg.get("params") or {}
        return lambda Xtr, ytr, Xte: lgbm_fit_predict(Xtr, ytr, Xte, params, seed)
    if cfg["model"] == "mlp":
        return lambda Xtr, ytr, Xte: mlp_fit_predict(
            Xtr, ytr, Xte, hidden=tuple(cfg.get("hidden", (64, 32))),
            alpha=float(cfg.get("alpha", 1e-3)), max_iter=int(cfg.get("max_iter", 300)), seed=seed)
    if cfg["model"] == "ridge":
        return lambda Xtr, ytr, Xte: ridge_fit_predict(Xtr, ytr, Xte, alpha=float(cfg.get("alpha", 10.0)))
    raise ValueError(f"modele inconnu: {cfg['model']}")


def _wide(pred: np.ndarray, idx: pd.MultiIndex, dates: pd.DatetimeIndex) -> pd.DataFrame:
    s = pd.Series(pred, index=pd.MultiIndex.from_arrays([idx.get_level_values(0),
                                                          idx.get_level_values(1)]))
    wide = s.unstack("symbol")
    return wide.reindex(index=dates)


def _net_sharpe_window(w: pd.DataFrame, closes: pd.DataFrame, funding: pd.DataFrame | None) -> float:
    res = run_panel_backtest(w, closes, CostModel(5.0, 1.0), funding_daily=funding)
    return float(sharpe(res["returns"]))


def nested_scores(ds: DatasetV2, cfg: dict, seed: int) -> tuple[pd.DataFrame, list[dict]]:
    """Walk-forward avec selection d'hyperparametres DANS le train (validation imbriquee).

    Pour chaque fold externe (train 365 / test 90 / embargo 7) :
      - validation interne = 180 derniers jours du train, purge 7 j ;
      - chaque config de la grille est entraînee sur [tr_s, tr_e-187), predite sur la
        validation interne, portee au portefeuille ``INNER_PORT`` (rangs, R=5, couts) ;
        critere = Sharpe net de la validation interne ;
      - la config gagnante est re-entrainee sur tout le train externe et predit le test.
    Aucun choix n'utilise le test.
    """
    X, cols = columns_for(ds, cfg["feat_set"])
    dates = ds.dates
    n = len(dates)
    date_pos = pd.Series(np.arange(n), index=dates)
    row_pos = date_pos.reindex(X.index.get_level_values(0)).to_numpy()
    grid = cfg["nested"]["grid"]
    inner_val_days = int(cfg["nested"].get("inner_val_days", INNER_VAL_DAYS))
    inner_purge = int(cfg["nested"].get("purge", PROTO["embargo"]))
    inner_port = PortSpec(**cfg["nested"].get("inner_port", INNER_PORT.as_dict()))
    scores = pd.DataFrame(np.nan, index=dates,
                          columns=sorted(X.index.get_level_values(1).unique()))
    chosen: list[dict] = []
    for tr_s, tr_e, te_s, te_e in purged_splits(n, PROTO["train"], PROTO["test"], PROTO["embargo"]):
        iv_s, iv_e = tr_e - inner_val_days, tr_e
        itr_s, itr_e = tr_s, iv_s - inner_purge
        best, best_val, inner_log = None, -np.inf, []
        for g in grid:
            y = label_array(ds, g["h"], cfg.get("net_label", False))
            m_tr = (row_pos >= itr_s) & (row_pos < itr_e) & np.isfinite(y)
            m_val = (row_pos >= iv_s) & (row_pos < iv_e)
            if m_tr.sum() < 200 or m_val.sum() == 0:
                continue
            fp = _fit_factory({"model": "lgbm", "params": g.get("params", {})}, seed)
            pred = fp(X.loc[m_tr, cols], y[m_tr], X.loc[m_val, cols])
            wide = _wide(pred, X.index[m_val], dates[iv_s:iv_e])
            w = build_weights(wide, ds.eligible, ds.closes.iloc[iv_s:iv_e], inner_port, beta=None)
            val = _net_sharpe_window(w, ds.closes.iloc[iv_s:iv_e],
                                     None if ds.funding_w is None else ds.funding_w.iloc[iv_s:iv_e])
            inner_log.append({"config": g, "inner_sharpe": round(val, 4)})
            if np.isfinite(val) and val > best_val:
                best, best_val = g, val
        if best is None:
            best = grid[0]
        y = label_array(ds, best["h"], cfg.get("net_label", False))
        m_tr = (row_pos >= tr_s) & (row_pos < tr_e) & np.isfinite(y)
        m_te = (row_pos >= te_s) & (row_pos < te_e)
        fp = _fit_factory({"model": "lgbm", "params": best.get("params", {})}, seed)
        pred = fp(X.loc[m_tr, cols], y[m_tr], X.loc[m_te, cols])
        wide = _wide(pred, X.index[m_te], dates[te_s:te_e])
        scores.loc[wide.index, wide.columns] = wide
        chosen.append({"fold": [int(tr_s), int(tr_e), int(te_s), int(te_e)],
                       "chosen": best, "inner_sharpe": round(float(best_val), 4),
                       "inner": inner_log})
    return scores, chosen


def get_scores(ds: DatasetV2, cfg: dict, seed: int, use_cache: bool = True) -> tuple[pd.DataFrame, list | None]:
    """Scores OOS (DataFrame large) pour une config et un seed ; cache parquet disque."""
    key = scores_cache_key(ds, cfg, seed)
    path = CACHE / f"{key}.parquet"
    meta_path = CACHE / f"{key}.json"
    if use_cache and path.exists():
        return pd.read_parquet(path), (json.loads(meta_path.read_text()) if meta_path.exists() else None)
    CACHE.mkdir(parents=True, exist_ok=True)
    if cfg["model"] == "nested":
        scores, meta = nested_scores(ds, cfg, seed)
    else:
        X, cols = columns_for(ds, cfg["feat_set"])
        y = pd.Series(label_array(ds, cfg["h"], cfg.get("net_label", False), key="v2"), index=X.index)
        scores = walkforward_scores(X, y, ds.dates, fit_predict=_fit_factory(cfg, seed),
                                    train=PROTO["train"], test=PROTO["test"], embargo=PROTO["embargo"])
        meta = None
    scores.to_parquet(path)
    if meta is not None:
        meta_path.write_text(json.dumps(meta, indent=1))
    return scores, meta


# ----------------------------------------------------------------------------- evaluation
def _extra_metrics(ds: DatasetV2, w: pd.DataFrame, ev: dict) -> dict:
    """Decomposition couts/funding, sous-periodes, exposition, RankIC OOS."""
    mask = ds.mask
    r_net = ev["returns_oos"].reindex(ds.dates[mask])
    res_gross = run_panel_backtest(w, ds.closes, CostModel(0.0, 0.0), funding_daily=None)
    res_cost = run_panel_backtest(w, ds.closes, CostModel(5.0, 1.0), funding_daily=None)
    r_gross = res_gross["returns"][mask]
    r_cost = res_cost["returns"][mask]
    oos_dates = ds.dates[mask]
    sub = {}
    for name, a, b in SUBPERIODS:
        m = (oos_dates >= pd.Timestamp(a, tz="UTC")) & (oos_dates <= pd.Timestamp(b, tz="UTC"))
        if m.sum() > 5:
            sub[name] = {"n": int(m.sum()), "sharpe_net": round(float(sharpe(r_net[m])), 4),
                         "sharpe_gross": round(float(sharpe(r_gross[m])), 4),
                         "mean_net_bps": round(float(r_net[m].mean() * 1e4), 3)}
    wv = w.reindex(index=ds.closes.index, columns=ds.closes.columns).fillna(0.0).to_numpy(float)
    gross_exp = np.abs(wv[mask]).sum(axis=1)
    nnz = (np.abs(wv[mask]) > 1e-9).sum(axis=1)
    maxw = np.abs(wv[mask]).max(axis=1)
    return {
        "gross_sharpe": round(float(sharpe(r_gross)), 4),
        "gross_t": round(float(t_stat(r_gross)), 4),
        "gross_bps_day": round(float(r_gross.mean() * 1e4), 3),
        "fees_bps_day": round(float((r_gross - r_cost).mean() * 1e4), 3),
        "funding_bps_day": round(float((r_cost - r_net).mean() * 1e4), 3),
        "net_bps_day": round(float(r_net.mean() * 1e4), 3),
        "dd_gross": round(float(max_drawdown((1 + r_gross).cumprod())), 4),
        "subperiods": sub,
        "gross_exposure_mean": round(float(gross_exp.mean()), 4),
        "names_held_mean": round(float(nnz.mean()), 2),
        "max_weight_mean": round(float(maxw.mean()), 4),
    }


def evaluate_trial(ds: DatasetV2, trial: dict, n_trials: int, use_cache: bool = True) -> dict:
    """Evalue un essai pre-enregistre (scores -> poids -> metriques du juge)."""
    cfg = trial["cfg"]
    seeds = list(cfg.get("seeds", [42]))
    per_seed: dict[int, pd.DataFrame] = {}
    metas: dict[int, list | None] = {}
    for sd in seeds:
        per_seed[sd], metas[sd] = get_scores(ds, cfg, int(sd), use_cache=use_cache)
    if len(seeds) == 1:
        scores = per_seed[seeds[0]]
    else:
        scores = sum(per_seed[s] for s in seeds) / float(len(seeds))
    spec = PortSpec(**cfg["port"]) if isinstance(cfg["port"], dict) else cfg["port"]
    beta = ds.beta if spec.beta_neutral else None
    w = build_weights(scores, ds.eligible, ds.closes, spec, beta=beta)
    ev = evaluate_weights(w, ds.closes, ds.funding_w, ds.mask, n_trials=n_trials, mults=STRESS)
    rec = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
           for k, v in ev.items() if k != "returns_oos"}
    rec.update({"id": trial["id"], "name": trial["name"], "role": trial.get("role", "secondary"),
                "model": cfg["model"], "feat_set": cfg["feat_set"], "h": int(cfg["h"]),
                "net_label": bool(cfg.get("net_label", False)), "seeds": seeds,
                "port": spec.as_dict(), "cfg": cfg})
    X, cols = columns_for(ds, cfg["feat_set"])
    rec["n_features"] = len(cols)
    rec.update(_extra_metrics(ds, w, ev))
    # RankIC OOS moyen du score (diagnostic)
    y_true = ds._labels.get((int(cfg["h"]), bool(cfg.get("net_label", False))))
    if y_true is None:
        y_true = label_matrix(ds, int(cfg["h"]), bool(cfg.get("net_label", False)))
        ds._labels[(int(cfg["h"]), bool(cfg.get("net_label", False)))] = y_true
    ics = []
    y_true = y_true.reindex(columns=scores.columns)
    for ts in scores.index[ds.mask]:
        if ts in y_true.index:
            ics.append(rank_ic(scores.loc[ts].to_numpy(float), y_true.loc[ts].to_numpy(float)))
    ics = np.asarray(ics, dtype=float)
    rec["rank_ic_oos"] = round(float(np.nanmean(ics)), 4) if np.isfinite(ics).any() else None
    rec["rank_ic_ir"] = round(float(np.nanmean(ics) / np.nanstd(ics)), 4) if np.isfinite(ics).any() else None
    # variantes multi-seeds
    if len(seeds) > 1:
        variants = {}
        for sd in seeds:
            ws = build_weights(per_seed[sd], ds.eligible, ds.closes, spec, beta=beta)
            evs = evaluate_weights(ws, ds.closes, ds.funding_w, ds.mask, n_trials=n_trials, mults=(1.0,))
            variants[str(sd)] = {"sharpe": round(float(evs["sharpe"]), 4),
                                 "t": round(float(evs["t"]), 4),
                                 "max_dd": round(float(evs["max_drawdown"]), 4),
                                 "sharpe_x2": round(float(evs["sharpe_x2.0"]), 4),
                                 "turnover": round(float(evs["turnover"]), 4)}
        sh = [v["sharpe"] for v in variants.values()]
        rec["seed_variants"] = variants
        rec["seed_dispersion"] = {"sharpe_min": float(min(sh)), "sharpe_max": float(max(sh)),
                                  "sharpe_mean": float(np.mean(sh)),
                                  "sharpe_std": float(np.std(sh)),
                                  "dd_max": float(max(v["max_dd"] for v in variants.values()))}
    if metas:
        m0 = metas[seeds[0]]
        if m0 is not None:
            rec["nested_choices"] = [c["chosen"] for c in m0]
            rec["nested_inner_sharpes"] = [c["inner_sharpe"] for c in m0]
    return rec


def check_thresholds(m: dict, thresholds: dict | None = None) -> dict[str, bool]:
    t = thresholds or {"sharpe_min": 0.8, "t_min": 2.0, "dsr_min": 0.95, "max_drawdown_max": 0.25,
                       "sharpe_x2_min": 0.8, "tsmom_30_sharpe": 0.741, "tsmom_30_t": 1.77,
                       "random_5_5_sharpe": -0.239}
    s = float(m["sharpe"])
    return {
        "sharpe>=0.8": s >= t["sharpe_min"],
        "t>=2": float(m["t"]) >= t["t_min"],
        "dsr>=0.95": float(m["dsr"]) >= t["dsr_min"],
        "max_dd<0.25": float(m["max_drawdown"]) < t["max_drawdown_max"],
        "sharpe_x2>=0.8": float(m["sharpe_x2.0"]) >= t["sharpe_x2_min"],
        "bat_tsmom_30": s > t["tsmom_30_sharpe"] and float(m["t"]) > t["tsmom_30_t"],
        "bat_random_5_5": s > t["random_5_5_sharpe"],
        "turnover<=1.0": float(m.get("turnover", 0.0)) <= 1.0,
    }


def verdict_for(m: dict) -> tuple[str, dict[str, bool]]:
    checks = check_thresholds(m)
    return ("GO" if all(checks.values()) else "NO-GO"), checks
