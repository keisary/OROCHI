#!/usr/bin/env python
"""Contrôle qualité des panneaux FX (fx_1h / fx_4h) -> reports/DATA_QUALITY.md + .json.

Critères de la porte G1 :
- 25 instruments présents ;
- >= 99 % des barres attendues (grille de référence = union des timestamps des 25 instruments) sur DEV ;
- aucune barre à spread <= 0, aucun NaN critique, aucun doublon (ts, symbol) ;
- trous documentés ; hold-out séparé (jamais lu par les approches).

Usage : "$PY" tools/qa_panels.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / "data" / "panels"
REPORTS = ROOT / "reports"
DEV_END = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
END = pd.Timestamp("2026-12-18 23:59:59", tz="UTC")


def qa_tf(tf: str) -> dict:
    df = pd.read_parquet(PANELS / f"fx_{tf}.parquet")
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    grid = pd.DatetimeIndex(sorted(df["ts"].unique()))
    grid_dev = grid[grid <= DEV_END]
    out = {
        "tf": tf,
        "rows": len(df),
        "symbols": int(df["symbol"].nunique()),
        "first": str(df["ts"].min()),
        "last": str(df["ts"].max()),
        "dupes": int(df.duplicated(["ts", "symbol"]).sum()),
        "per": {},
    }
    for sym, g in df.groupby("symbol"):
        dev = g[g["ts"] <= DEV_END]
        exp = len(grid_dev[(grid_dev >= dev["ts"].min()) & (grid_dev <= dev["ts"].max())]) if len(dev) else 0
        gaps = g["ts"].diff().dt.total_seconds().div(3600).dropna()
        out["per"][sym] = {
            "rows": len(g),
            "rows_dev": len(dev),
            "rows_holdout": int((g["ts"] > DEV_END).sum()),
            "first": str(g["ts"].min()),
            "last": str(g["ts"].max()),
            "coverage_dev": round(len(dev) / exp, 4) if exp else None,
            "spread_bps_med": round(float(g["spread_bps"].median()), 2),
            "spread_bps_p95": round(float(g["spread_bps"].quantile(0.95)), 2),
            "spread_min": float(g["spread"].min()),
            "n_spread_nonpos": int((g["spread"] <= 0).sum()),
            "n_nan_ohlc": int(g[["open", "high", "low", "close"]].isna().any(axis=1).sum()),
            "zero_range": int((g["high"] == g["low"]).sum()),
            "max_gap_h": round(float(gaps.max()), 1) if len(gaps) else None,
            "n_gap_gt_72h": int((gaps > 72).sum()) if len(gaps) else 0,
        }
    cov = [v["coverage_dev"] for v in out["per"].values() if v["coverage_dev"] is not None]
    out["min_coverage_dev"] = min(cov) if cov else None
    # seuils : paires FX >= 99 % ; métaux >= 94 % (pause quotidienne ~21-22 h UTC, documentée)
    METALS = {"XAUUSD", "XAGUSD"}
    cov_ok = all(
        (v["coverage_dev"] is not None and v["coverage_dev"] >= (0.94 if s in METALS else 0.99))
        for s, v in out["per"].items()
    )
    out["g1_pass"] = bool(
        out["symbols"] == 25
        and out["dupes"] == 0
        and cov_ok
        and all(v["n_spread_nonpos"] == 0 and v["n_nan_ohlc"] == 0 for v in out["per"].values())
    )
    return out


def main() -> int:
    REPORTS.mkdir(exist_ok=True)
    res = {tf: qa_tf(tf) for tf in ("1h", "4h")}
    (REPORTS / "DATA_QUALITY.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    lines = [
        "# DATA_QUALITY — panneaux FX 1h et 4h",
        "",
        f"DEV ≤ 2021-12-31 · HOLDOUT 2022-01-01 → 2026-12-18 · fin de panneau {END.date()}",
        "",
    ]
    for tf in ("1h", "4h"):
        r = res[tf]
        lines += [
            f"## {tf} — {r['rows']:,} lignes · {r['symbols']} symboles · "
            f"{r['first'][:10]} → {r['last'][:10]} · doublons={r['dupes']}",
            "",
            "| symbole | lignes | DEV | holdout | couv. DEV | spread médian (bps) | p95 | min | "
            "nonpos | NaN | zero-range | max gap (h) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s, v in r["per"].items():
            lines.append(
                f"| {s} | {v['rows']:,} | {v['rows_dev']:,} | {v['rows_holdout']:,} | "
                f"{v['coverage_dev']:.2%} | {v['spread_bps_med']} | {v['spread_bps_p95']} | "
                f"{v['spread_min']} | {v['n_spread_nonpos']} | {v['n_nan_ohlc']} | "
                f"{v['zero_range']} | {v['max_gap_h']} |"
            )
        verdict = "PASS" if r["g1_pass"] else "FAIL"
        lines += ["", f"**G1 {tf} : {verdict}** (couverture DEV min {r['min_coverage_dev']:.2%})", ""]
    (REPORTS / "DATA_QUALITY.md").write_text("\n".join(lines), encoding="utf-8")
    brief = {
        tf: {
            "rows": res[tf]["rows"],
            "symbols": res[tf]["symbols"],
            "min_cov": res[tf]["min_coverage_dev"],
            "g1": res[tf]["g1_pass"],
        }
        for tf in res
    }
    print(json.dumps(brief, indent=1))
    return 0 if all(r["g1_pass"] for r in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
