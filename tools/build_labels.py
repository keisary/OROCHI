#!/usr/bin/env python
"""Construit les labels FX (L1, L1cs, L3, L5) pour 1h et 4h -> data/labels/*.parquet + stats.

Usage : "$PY" tools/build_labels.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labels.fx_labels import LABEL_H, build_labels  # noqa: E402

PANELS = ROOT / "data" / "panels"
OUT = ROOT / "data" / "labels"
REPORTS = ROOT / "reports"


def stats_tf(f: pd.DataFrame, tf: str) -> dict:
    hs = LABEL_H[tf]
    out = {"rows": len(f), "symbols": int(f["symbol"].nunique()), "horizons": {}}
    for h in hs:
        l3 = f[f"l3_{h}"]
        vc = l3.value_counts(dropna=False)
        out["horizons"][str(h)] = {
            "l1_mean": round(float(f[f"l1_{h}"].mean()), 4),
            "l1_std": round(float(f[f"l1_{h}"].std()), 4),
            "l1_nan": round(float(f[f"l1_{h}"].isna().mean()), 4),
            "l3_up": round(float(vc.get(1.0, 0) / len(f)), 4),
            "l3_down": round(float(vc.get(-1.0, 0) / len(f)), 4),
            "l3_zero": round(float(vc.get(0.0, 0) / len(f)), 4),
            "l3_nan": round(float(vc.get(np.nan, 0) / len(f)), 4),
            "l5_mean": round(float(f[f"l5_{h}"].mean()), 4),
            "l5_std": round(float(f[f"l5_{h}"].std()), 4),
            "l5_nan": round(float(f[f"l5_{h}"].isna().mean()), 4),
            "l1cs_std": round(float(f[f"l1cs_{h}"].std()), 4),
        }
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    summary = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    for tf in ("1h", "4h"):
        panel = pd.read_parquet(PANELS / f"fx_{tf}.parquet")
        t0 = time.time()
        lab = build_labels(panel, tf)
        dt = time.time() - t0
        path = OUT / f"fx_{tf}_labels.parquet"
        lab.to_parquet(path, index=False, compression="zstd")
        st = stats_tf(lab, tf)
        st["seconds"] = round(dt, 1)
        st["size_mb"] = round(path.stat().st_size / 1e6, 1)
        st["n_cols"] = int(lab.shape[1])
        summary[tf] = st
        print(f"{tf}: {len(lab):,} lignes, {lab.shape[1] - 2} colonnes, {dt:.1f}s, {st['size_mb']} Mo")
        for h, v in st["horizons"].items():
            print(
                "  h=",
                h,
                "l3 up/down/0/nan =",
                v["l3_up"],
                v["l3_down"],
                v["l3_zero"],
                v["l3_nan"],
                "| l1 std",
                v["l1_std"],
                "| l5 mean",
                v["l5_mean"],
            )
    (REPORTS / "LABELS_STATS.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
