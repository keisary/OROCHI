"""Expériences sur l'INNER-VALIDATION uniquement (jamais les fenêtres test OOS).

Pour chaque fold externe (train 365 j), on ajuste le modèle sur l'inner-train
(200 j) et on prédit l'inner-val (le reste du train, après purge). On compare
ensuite des constructions de portefeuille (sizing, seuil, plafond, vol cible,
cap DD, rythme de rebalancement, label, features) par le Sharpe net moyen sur
ces fenêtres internes. Sert à CHOISIR le design ; les essais pré-enregistrés
(E03+) évaluent ensuite le candidat sur les fenêtres test OOS.

Usage : "$PY" -m approaches.a4_filtre.inner_experiments
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits

from approaches.a4_filtre.src.dataset import build_dataset
from approaches.a4_filtre.src.features import FEATURES_V2
from approaches.a4_filtre.src.nested import (
    GRID, INNER_PURGE, INNER_TRAIN, _fit_predict, train_rows,
)
from approaches.a4_filtre.src.portfolio import PortfolioCfg, build_weights

SCRATCH = Path("C:/Users/User/AppData/Local/hermes/cache/scratch/a4deep")
SCRATCH.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent


def inner_val_predictions(ds, splits, tag: str = "tb", seeds=(42,)) -> list[dict]:
    """Prédictions inner-val par fold (inner-train 200 j -> inner-val), cache disque."""
    cache = SCRATCH / f"inner_val_{tag}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    sig = ds["sig"]
    idx = sig["date_idx"].to_numpy()
    feats = ds["features"]
    out = []
    for fold_id, (tr_s, tr_e, te_s, te_e) in enumerate(splits):
        inner_tr_end = int(tr_s) + INNER_TRAIN
        inner_val_start = inner_tr_end + INNER_PURGE
        m_tr = train_rows(sig, int(tr_s), inner_tr_end, inner_val_start, ds["horizon"])
        m_va = (idx >= inner_val_start) & (idx < int(tr_e)) & sig["label"].notna().to_numpy()
        if int(m_tr.sum()) < 300 or int(m_va.sum()) < 50:
            continue
        tr_df = sig.loc[m_tr]
        va_df = sig.loc[m_va].copy()
        best_auc, best = -1.0, None
        for g in GRID:
            pv = _fit_predict(tr_df, va_df, g, feats, seeds=(42,))
            a = _auc(va_df["label"].to_numpy(), pv)
            if np.isfinite(a) and a > best_auc:
                best_auc, best = float(a), dict(g)
        p = _fit_predict(tr_df, va_df, best, feats, seeds=seeds)
        va_df["prob"] = p
        va_df["fold"] = fold_id
        out.append({
            "fold": fold_id, "start": int(inner_val_start), "end": int(tr_e),
            "rows": va_df[["date_idx", "ts", "symbol", "side", "prob", "label", "fold"]].reset_index(drop=True),
            "params": best, "auc": float(best_auc),
        })
    cache.write_bytes(pickle.dumps(out))
    return out


def _auc(y, p) -> float:
    y = np.asarray(y, float); p = np.asarray(p, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def eval_inner(vals, ds, cfg: PortfolioCfg, per_fold: bool = False) -> dict:
    """Sharpe net (couts 5+1 bps) sur les fenetres inner-val, concatenees."""
    closes = ds["closes"]
    funding = ds["funding"]
    cost = CostModel(5.0, 1.0)
    rets = []
    fold_sh = []
    for v in vals:
        rows = v["rows"]
        start, end = int(v["start"]), int(v["end"])
        lo = max(0, start - 80)
        d_sl = ds["dates"][lo:end]
        c_sl = closes.iloc[lo:end]
        f_sl = None if funding is None else funding.iloc[lo:end]
        tmp = rows[["ts", "symbol", "side"]].copy()
        prob = pd.Series(rows["prob"].to_numpy(), index=tmp.index)
        w, _diag = build_weights(tmp, prob, d_sl, closes.columns, c_sl, f_sl,
                                 cfg, start_idx=start - lo)
        res = run_panel_backtest(w, c_sl, cost, funding_daily=f_sl)
        seg = res["returns"].iloc[start - lo:]
        rets.append(seg)
        if per_fold:
            fold_sh.append(float(summarize_metrics(seg, n_trials=1)["sharpe"]))
    r = pd.concat(rets)
    m = summarize_metrics(r, n_trials=1)
    out = {"sharpe": float(m["sharpe"]), "t": float(m["t_stat"]), "maxdd": float(m["max_drawdown"]),
           "n": int(m["n_periods"]), "total": float(m["total_return"])}
    if per_fold:
        out["fold_sharpe"] = fold_sh
    return out


def default_cfgs() -> dict[str, PortfolioCfg]:
    base = dict(sizing="lin", threshold=0.55, cap=0.10, rebal=7, vol_target=0.35,
                dd_start=0.10, dd_max=0.25)
    return {
        "ref_v2_full": PortfolioCfg(**base),
        "no_dd": PortfolioCfg(**{**base, "dd_start": None, "dd_max": None}),
        "no_vt": PortfolioCfg(**{**base, "vol_target": None}),
        "no_cap": PortfolioCfg(**{**base, "cap": None}),
        "rebal_1": PortfolioCfg(**{**base, "rebal": 1}),
        "rebal_14": PortfolioCfg(**{**base, "rebal": 14}),
        "thr_040": PortfolioCfg(**{**base, "threshold": 0.40}),
        "thr_050": PortfolioCfg(**{**base, "threshold": 0.50}),
        "thr_060": PortfolioCfg(**{**base, "threshold": 0.60}),
        "thr_065": PortfolioCfg(**{**base, "threshold": 0.65}),
        "quant_030": PortfolioCfg(**{**base, "quantile": 0.30, "threshold": 0.0}),
        "quant_020": PortfolioCfg(**{**base, "quantile": 0.20, "threshold": 0.0}),
        "equal": PortfolioCfg(**{**base, "sizing": "equal"}),
        "pow2": PortfolioCfg(**{**base, "sizing": "pow", "gamma": 2.0}),
        "vt_025": PortfolioCfg(**{**base, "vol_target": 0.25}),
        "vt_045": PortfolioCfg(**{**base, "vol_target": 0.45}),
        "vt_035_nocap": PortfolioCfg(**{**base, "cap": None}),
    }


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "tb"
    label_kind = "tb" if tag == "tb" else "sign"
    ds = build_dataset(label_kind=label_kind)
    splits = list(purged_splits(ds["n"], 365, 90, 7))
    t0 = time.time()
    vals = inner_val_predictions(ds, splits, tag=tag)
    print(f"inner-val predictions: {len(vals)} folds, {round(time.time()-t0,1)} s")
    aucs = [v["auc"] for v in vals]
    print(f"AUC inner-val: mean {np.mean(aucs):.3f} min {np.min(aucs):.3f} max {np.max(aucs):.3f}")

    rows = []
    for name, cfg in default_cfgs().items():
        m = eval_inner(vals, ds, cfg)
        rows.append({"cfg": name, **m})
        print(f"{name:16s} sharpe={m['sharpe']:.3f} t={m['t']:.2f} dd={m['maxdd']:.3f} n={m['n']}")
    out = {"tag": tag, "aucs": {"mean": float(np.mean(aucs)), "min": float(np.min(aucs)),
                                "max": float(np.max(aucs))}, "cfgs": rows}
    (HERE / f"inner_experiments_{tag}.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
