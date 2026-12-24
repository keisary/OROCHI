"""A1 — diagnostic de la queue extrême de L1 (DEV uniquement) + plancher de volatilité.

Vérifie pourquoi l1_1 a skew ≈ −969 et kurt ≈ 985 564 : σ_t (std glissante de ret1 sur W barres)
peut être quasi nulle (marché calme, heures creuses, week-end), ce qui explose r/(σ√h).
Teste : (a) plancher σ_fl = max(σ_t, q10(σ) par symbole), (b) EWMA plus long (span = 4W).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics.diag_common import EXT_H, SIGMA_W, ensure_out, load_panel_dev  # noqa: E402


def qstats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    s = pd.Series(x)
    q = s.quantile([0.001, 0.01, 0.5, 0.99, 0.999]).to_list()
    return {
        "n": len(x),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "skew": float(s.skew()),
        "kurt": float(s.kurt()),
        "min": float(s.min()),
        "q001": float(q[0]),
        "q01": float(q[1]),
        "q50": float(q[2]),
        "q99": float(q[3]),
        "q999": float(q[4]),
        "max": float(s.max()),
        "share_abs_gt3": float((np.abs(x) > 3).mean()),
        "share_abs_gt5": float((np.abs(x) > 5).mean()),
        "share_abs_gt10": float((np.abs(x) > 10).mean()),
    }


def run_tf(tf: str) -> dict:
    p = load_panel_dev(tf)
    w = SIGMA_W[tf]
    hs = EXT_H[tf]
    sig_all, sigfl_all = [], []
    per_sym = {}
    rows_ext = []
    dist = {}
    for _, g0 in p.groupby("symbol", sort=True):
        g = g0.sort_values("ts").reset_index(drop=True)
        c = g["close"].to_numpy(dtype=float)
        n = len(c)
        ret1 = np.full(n, np.nan)
        ret1[1:] = c[1:] / c[:-1] - 1.0
        sigma = pd.Series(ret1).rolling(w, min_periods=w).std(ddof=1).to_numpy()
        floor = np.nanquantile(sigma, 0.10)
        sig_fl = np.maximum(sigma, floor)
        sig_ew = pd.Series(ret1).ewm(span=4 * w, min_periods=w).std().to_numpy()
        per_sym[g["symbol"].iloc[0]] = {
            "floor_q10": float(floor),
            "sigma_median": float(np.nanmedian(sigma)),
            "sigma_min": float(np.nanmin(sigma)),
            "share_below_floor": float((sigma < floor).mean()),
        }
        sig_all.append(sigma)
        sigfl_all.append(sig_fl)
        if tf == "1h" and "l1_1" in dist:
            pass
        for h in hs:
            fwd = np.full(n, np.nan)
            if h < n:
                fwd[: n - h] = c[h:] / c[: n - h] - 1.0
            l1_raw = fwd / (sigma * np.sqrt(h))
            l1_fl = fwd / (sig_fl * np.sqrt(h))
            l1_ew = fwd / (sig_ew * np.sqrt(h))
            dist.setdefault(h, {"raw": [], "floor": [], "ewma": []})
            dist[h]["raw"].append(l1_raw)
            dist[h]["floor"].append(l1_fl)
            dist[h]["ewma"].append(l1_ew)
            if h == 1:
                idx = np.argsort(-np.abs(np.nan_to_num(l1_raw, nan=0.0)))[:8]
                for i in idx:
                    if np.isfinite(l1_raw[i]):
                        rows_ext.append(
                            {
                                "symbol": g["symbol"].iloc[0],
                                "ts": str(pd.Timestamp(g["ts"].iloc[i])),
                                "ret1": float(ret1[i + 1]) if i + 1 < n else None,
                                "fwd_1": float(fwd[i]),
                                "sigma": float(sigma[i]),
                                "floor": float(floor),
                                "l1_raw": float(l1_raw[i]),
                                "l1_floor": float(l1_fl[i]),
                            }
                        )
    sig_cat = np.concatenate([s[np.isfinite(s)] for s in sig_all])
    sigfl_cat = np.concatenate([s[np.isfinite(s)] for s in sigfl_all])
    out = {
        "tf": tf,
        "sigma_w": w,
        "n_sigma_obs": len(sig_cat),
        "sigma_quantiles": {
            k: float(v)
            for k, v in zip(
                ["q001", "q01", "q05", "q10", "q25", "q50", "q90", "q99", "q999"],
                np.nanquantile(sig_cat, [0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.90, 0.99, 0.999]),
                strict=True,
            )
        },
        "sigma_min": float(sig_cat.min()),
        "sigma_max": float(sig_cat.max()),
        "n_sigma_zero": int((sig_cat == 0).sum()),
        "share_sigma_lt_1e6": float((sig_cat < 1e-6).mean()),
        "share_below_floor_all": float(np.mean(sig_cat < sigfl_cat)),
        "per_symbol_floor": per_sym,
        "extremes_l1_1_raw": rows_ext,
        "distributions": {},
    }
    for h, d in dist.items():
        out["distributions"][str(h)] = {
            "raw": qstats(np.concatenate(d["raw"])),
            "floor": qstats(np.concatenate(d["floor"])),
            "ewma": qstats(np.concatenate(d["ewma"])),
        }
    return out


def main() -> int:
    ensure_out()
    res = {}
    for tf in ("1h", "4h"):
        print("...", tf, flush=True)
        res[tf] = run_tf(tf)
        r = res[tf]
        print(
            tf,
            "sigma q10",
            round(r["sigma_quantiles"]["q10"], 6),
            "min",
            r["sigma_min"],
            "share<floor",
            round(r["share_below_floor_all"], 4),
            "n_sigma_zero",
            r["n_sigma_zero"],
            flush=True,
        )
        for h in ("1", "4", "8", "24", "48", "120", "240") if tf == "1h" else ("1", "2", "6", "12", "30", "60"):
            if h in r["distributions"]:
                dd = r["distributions"][h]
                print(
                    "  h",
                    h,
                    "raw skew/kurt",
                    round(dd["raw"]["skew"], 1),
                    round(dd["raw"]["kurt"], 0),
                    "| floor skew/kurt",
                    round(dd["floor"]["skew"], 2),
                    round(dd["floor"]["kurt"], 1),
                    "| ewma skew",
                    round(dd["ewma"]["skew"], 2),
                    "| raw |x|>3",
                    round(dd["raw"]["share_abs_gt3"], 4),
                    "floor |x|>3",
                    round(dd["floor"]["share_abs_gt3"], 4),
                    flush=True,
                )
    out = ROOT / "reports" / "diag" / "a1_l1_floor.json"
    out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
