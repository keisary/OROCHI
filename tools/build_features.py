#!/usr/bin/env python
"""Construit les features FX (1h et 4h) -> data/features/fx_{tf}_features.parquet.

Usage : PY="...python-3.14.9..."; "$PY" tools/build_features.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features.fx_features import build_features  # noqa: E402

PANELS = ROOT / "data" / "panels"
OUT = ROOT / "data" / "features"
REPORTS = ROOT / "reports"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    p1 = pd.read_parquet(PANELS / "fx_1h.parquet")
    p4 = pd.read_parquet(PANELS / "fx_4h.parquet")
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    for tf, panel, extra in (("1h", p1, None), ("4h", p4, p1)):
        t0 = time.time()
        f = build_features(panel, tf, panel_1h=extra)
        dt = time.time() - t0
        path = OUT / f"fx_{tf}_features.parquet"
        f.to_parquet(path, index=False, compression="zstd")
        na = f.drop(columns=["ts", "symbol"]).isna().mean()
        summary[tf] = {
            "rows": int(len(f)), "n_features": int(f.shape[1] - 2),
            "seconds": round(dt, 1), "size_mb": round(path.stat().st_size / 1e6, 1),
            "nan_share_overall": round(float(na.mean()), 4),
            "nan_top": {k: round(float(v), 3) for k, v in na.sort_values(ascending=False).head(8).items()},
        }
        print(f"{tf}: {len(f):,} lignes, {f.shape[1]-2} features, {dt:.1f}s, {summary[tf]['size_mb']} Mo -> {path}")
        del f
    (REPORTS / "FEATURES_BUILD.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
