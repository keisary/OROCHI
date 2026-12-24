"""A2 — screening univarié (IC Spearman) des features vs L1cs (plancher σ) et L3, sur DEV.

Horizons : 1h → {1,4,8,24,48,120,240} barres ; 4h → {1,2,6,12,30,60} barres (= 4h..240h).
IC calculé par année (2015..2021) et par horizon, sur les features normalisées (comme les modèles :
z-score cross-section ±3, NaN→0) + labels étendus avec plancher de volatilité q10 par symbole.

Sorties : reports/diag/a2_ic_{tf}.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics.diag_common import EXT_H, build_labels_ext, ensure_out, load_features_dev  # noqa: E402

MOMENTUM_PREFIX = ("ret_", "mom_sharpe_", "ma_gap_", "ma_slope_", "boll_z_", "bb_pos_", "dd_", "rsi_")


def rank_corr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman colonne par colonne entre X (n,F) et y (n,), sans NaN."""
    rx = np.apply_along_axis(rankdata, 0, X).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rx -= rx.mean(axis=0)
    ry -= ry.mean()
    den = np.sqrt((rx**2).sum(axis=0) * (ry**2).sum())
    return np.where(den > 0, (rx.T @ ry) / den, np.nan)


def run_tf(tf: str) -> dict:
    meta, cols, X = load_features_dev(tf, normalize=True)
    lab = build_labels_ext(tf)
    # alignement : même ordre (ts, symbol)
    m = meta.merge(lab, on=["ts", "symbol"], how="left", validate="one_to_one")
    assert len(m) == len(meta), "merge size mismatch"
    ts = m["ts"].to_numpy()
    years = pd.DatetimeIndex(ts).year.to_numpy()
    hs = EXT_H[tf]
    F = len(cols)
    out_ic = {
        str(h): {"l1cs": np.full((7, F), np.nan), "l3": np.full((7, F), np.nan)} for h in hs
    }
    yrs = list(range(2015, 2022))
    for yi, yr in enumerate(yrs):
        mask = years == yr
        Xy = X[mask]
        for h in hs:
            y = m[f"l1cs_{h}"].to_numpy()[mask].astype(np.float64)
            v = np.isfinite(y)
            if v.sum() > 1000:
                out_ic[str(h)]["l1cs"][yi] = rank_corr(Xy[v], y[v])
            y3 = m[f"l3_{h}"].to_numpy()[mask].astype(np.float64)
            v3 = np.isfinite(y3)
            if v3.sum() > 1000:
                out_ic[str(h)]["l3"][yi] = rank_corr(Xy[v3], y3[v3])
        print(tf, yr, "done", flush=True)

    res = {"tf": tf, "hs": list(hs), "years": yrs, "features": cols, "ic_l1cs": {}, "ic_l3": {}}
    for h in hs:
        a = out_ic[str(h)]["l1cs"]
        b = out_ic[str(h)]["l3"]
        res["ic_l1cs"][str(h)] = {
            "mean": np.nanmean(a, axis=0).round(5).tolist(),
            "per_year": np.round(a, 4).tolist(),
            "sign_consistency": np.nanmax(
                np.stack([(a > 0).mean(axis=0), (a < 0).mean(axis=0)]), axis=0
            ).round(3).tolist(),
        }
        res["ic_l3"][str(h)] = {
            "mean": np.nanmean(b, axis=0).round(5).tolist(),
            "per_year": np.round(b, 4).tolist(),
        }

    # --- colinéarité (Pearson sur features normalisées, DEV entier)
    Xc = X.astype(np.float64)
    Xc = Xc - Xc.mean(axis=0)
    sd = Xc.std(axis=0)
    corr = (Xc.T @ Xc) / (len(Xc) * np.where(sd > 0, sd, 1.0)[:, None] * np.where(sd > 0, sd, 1.0)[None, :] + 1e-12)
    np.fill_diagonal(corr, 0.0)
    pairs = []
    for i in range(F):
        for j in range(i + 1, F):
            if abs(corr[i, j]) > 0.90:
                pairs.append((cols[i], cols[j], round(float(corr[i, j]), 4)))
    pairs.sort(key=lambda x: -abs(x[2]))
    involved = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    res["colinearity"] = {
        "threshold": 0.90,
        "n_pairs": len(pairs),
        "n_features_involved": len(involved),
        "top_pairs": pairs[:40],
    }

    # --- meilleures features stables
    means = np.stack([np.array(res["ic_l1cs"][str(h)]["mean"]) for h in hs])  # (H, F)
    cons = np.stack([np.array(res["ic_l1cs"][str(h)]["sign_consistency"]) for h in hs])
    score = np.nanmax(np.abs(means) * cons, axis=0)
    order = np.argsort(-np.nan_to_num(score, nan=0.0))
    top = []
    for i in order[:15]:
        hbest = int(np.nanargmax(np.abs(means[:, i]) * cons[:, i]))
        top.append(
            {
                "feature": cols[i],
                "score": round(float(score[i]), 4),
                "best_h": hs[hbest],
                "ic_mean_by_h": {str(h): round(float(means[j, i]), 4) for j, h in enumerate(hs)},
                "consistency_by_h": {str(h): round(float(cons[j, i]), 2) for j, h in enumerate(hs)},
            }
        )
    res["top15_stable"] = top

    # --- mean-reversion vs momentum
    mom_idx = [i for i, c in enumerate(cols) if c.startswith(MOMENTUM_PREFIX)]
    other_idx = [i for i in range(F) if i not in mom_idx]
    sign_by_h = {}
    for j, h in enumerate(hs):
        mv = means[j, mom_idx]
        sign_by_h[str(h)] = {
            "momentum_family_mean_ic": round(float(np.nanmean(mv)), 4),
            "momentum_family_share_pos": round(float(np.nanmean(mv > 0)), 3),
            "other_family_mean_ic": round(float(np.nanmean(means[j, other_idx])), 4),
            "share_features_abs_ic_gt_0.01": round(float(np.nanmean(np.abs(means[j]) > 0.01)), 3),
            "max_abs_ic": round(float(np.nanmax(np.abs(means[j]))), 4),
        }
    # détail ret_k
    ret_cols = [c for c in cols if c.startswith("ret_")]
    ret_ic = {
        c: {str(h): round(float(means[j, cols.index(c)]), 4) for j, h in enumerate(hs)} for c in ret_cols
    }
    res["momentum_vs_reversion"] = {
        "by_h": sign_by_h,
        "ret_ic_by_h": ret_ic,
        "n_momentum_features": len(mom_idx),
    }
    return res


def main() -> int:
    ensure_out()
    for tf in ("1h", "4h"):
        if len(sys.argv) > 1 and sys.argv[1] != tf:
            continue
        print("=== IC", tf, flush=True)
        res = run_tf(tf)
        out = ROOT / "reports" / "diag" / f"a2_ic_{tf}.json"
        out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print("wrote", out, flush=True)
        # affichage condensé
        print(
            "colinéarité:",
            res["colinearity"]["n_pairs"],
            "paires /",
            res["colinearity"]["n_features_involved"],
            "features",
        )
        print("top5:", [(t["feature"], t["best_h"], t["score"]) for t in res["top15_stable"][:5]])
        print("mrv:", res["momentum_vs_reversion"]["by_h"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
