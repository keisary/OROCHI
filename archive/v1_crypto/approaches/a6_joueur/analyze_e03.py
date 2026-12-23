"""Diagnostics post-hoc A6-E03 (meme essai pre-enregistre, aucun nouveau parametre).

Calcule : DSR a differents n_trials (3 local, 116 cumule), courbe de drawdown (dates pic/creux),
statistiques d'exposition, correlation poids x features, recouvrement avec E01 et avec le prior
momentum. Ecrit results/e03_analysis.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from approaches.a6_joueur.src import data as D
from approaches.a6_joueur.src.pipeline import evaluate_oos_v2
from socle.backtest.metrics import deflated_sharpe_ratio

RES = ROOT / "approaches/a6_joueur/results"


def main() -> None:
    ds = D.build_dataset(D.load_panel(), feature_set="v2")
    z = np.load(RES / "final_weights.npz", allow_pickle=True)
    w = z["weights"].astype(np.float64)
    sw = z["seed_weights"].astype(np.float64)
    rw = z["raw_weights"].astype(np.float64)
    cov = z["covered"].astype(bool)
    ev = evaluate_oos_v2(ds, w, cov, n_trials=3, seed_weights=sw, raw_weights=rw)
    r = ev["returns"]
    eq = (1 + r).cumprod()
    dd = 1 - eq / eq.cummax()
    trough = dd.idxmax()
    peak = eq.loc[:trough].idxmax()

    idx = np.where(cov)[0]
    idx = idx[idx < len(ds.dates) - 1]
    W = w[idx]
    gross = np.abs(W).sum(axis=1)
    hhi = (W * W).sum(axis=1)
    maxw = np.abs(W).max(axis=1)
    nlong = (W > 1e-9).sum(axis=1)
    nshort = (W < -1e-9).sum(axis=1)

    # correlation poids x features (cross-section par jour)
    X = ds.features[idx]
    corr = {}
    for fi, name in enumerate(D.FEATURE_NAMES_V2):
        cs = []
        for t in range(len(idx)):
            a, b = W[t], X[t, :, fi].astype(np.float64)
            msk = ds.elig[idx[t]]
            if a.std() > 1e-12 and b[msk].std() > 1e-12:
                cs.append(float(np.corrcoef(a[msk], b[msk])[0, 1]))
        corr[name] = float(np.mean(cs))

    # recouvrement avec E01 et avec le prior momentum
    e01 = np.load(RES / "diag_e01_cuda.npz", allow_pickle=True)
    w01 = e01["weights"].astype(np.float64)
    mom_i = D.MOM_IDX_V2
    overlaps, ov01 = [], []
    for t in idx:
        msk = ds.elig[t]
        if msk.sum() < 3:
            continue
        sc = ds.features[t, :, mom_i].astype(np.float64)
        sc = np.where(msk, sc, 0.0)
        sc = sc - sc.mean()
        den = np.abs(sc).sum()
        a = w[t]
        if a.std() <= 1e-12:
            continue
        if den > 1e-12:
            wp = sc / den
            overlaps.append(float(np.corrcoef(a[msk], wp[msk])[0, 1]))
        b = w01[t]
        if b.std() > 1e-12:
            ov01.append(float(np.corrcoef(a[msk], b[msk])[0, 1]))

    dsr_by_n = {str(n): float(deflated_sharpe_ratio(r, n_trials=n)) for n in (1, 3, 47, 83, 115, 116)}
    out = {
        "trial": "A6-E03",
        "sharpe_oos": ev["summary"]["sharpe_oos"],
        "dsr_by_n_trials": dsr_by_n,
        "drawdown": {"max_dd": float(dd.max()), "peak": str(peak.date()), "trough": str(trough.date())},
        "weights_stats": {
            "mean_gross_lev": float(gross.mean()), "p95_gross_lev": float(np.percentile(gross, 95)),
            "mean_hhi": float(hhi.mean()), "mean_max_abs_w": float(maxw.mean()),
            "mean_n_long": float(nlong.mean()), "mean_n_short": float(nshort.mean()),
        },
        "feature_corr": {k: round(v, 3) for k, v in sorted(corr.items(), key=lambda kv: -abs(kv[1]))},
        "overlap_with_E01_mean_corr": float(np.mean(ov01)),
        "overlap_with_mom_prior_mean_corr": float(np.mean(overlaps)),
    }
    (RES / "e03_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
