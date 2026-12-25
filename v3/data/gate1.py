"""OROCHI v3 — PORTE 1 : univers 1h bid+ask multi-actifs, QA, DST réelle (zoneinfo), profils de spread.

Sorties : data/v3/panel_1h_dev.parquet (39 instruments, DEV), data/v3/calendar_1h_dev.parquet,
reports/v3/gate1_qa.json, reports/v3/gate1_spread_profiles.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import (  # noqa: E402
    DEV_END,
    LOCAL_TZ_FOR,
    NEW_CODES,
    TZ,
    V3_DATA,
    ensure_dirs,
    save_json,
)

DUKA = Path("D:/SKULD/data/bars/1h")
COLS = ["ts", "symbol", "open", "high", "low", "close", "volume", "bid_close", "ask_close", "spread", "spread_bps"]


def _build_new(code: str) -> tuple[pd.DataFrame | None, int]:
    b = pd.read_parquet(DUKA / code / "bid.parquet")
    a = pd.read_parquet(DUKA / code / "ask.parquet")
    b.index = pd.to_datetime(b.index, utc=True)
    a.index = pd.to_datetime(a.index, utc=True)
    both = b.join(a, lsuffix="_b", rsuffix="_a", how="inner")
    both = both[(both.index <= DEV_END)]
    if len(both) == 0:
        return None, 0
    out = pd.DataFrame(index=both.index)
    out["symbol"] = code
    for c in ("open", "high", "low", "close"):
        out[c] = (both[f"{c}_b"] + both[f"{c}_a"]) / 2.0
    out["volume"] = both["volume_b"]
    out["bid_close"] = both["close_b"]
    out["ask_close"] = both["close_a"]
    out["spread"] = out["ask_close"] - out["bid_close"]
    out["spread_bps"] = out["spread"] / out["close"] * 1e4
    n_bad = int((out["spread"] <= 0).sum())
    out = out[out["spread"] > 0]
    out.index.name = "ts"
    out = out.reset_index()
    return out[COLS], n_bad


def build_panel() -> dict:
    ensure_dirs()
    f = pd.read_parquet(ROOT / "data/panels/fx_1h.parquet")
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    f = f[f["ts"] <= DEV_END][COLS]
    parts = [f]
    per_new = {}
    for code in NEW_CODES:
        d, nb = _build_new(code)
        if d is None:
            per_new[code] = {"status": "missing"}
            continue
        parts.append(d)
        per_new[code] = {"rows": len(d), "dropped_spread_nonpos": nb}
        print(code, len(d), d["ts"].min(), d["ts"].max(), flush=True)
    panel = pd.concat(parts, ignore_index=True).sort_values(["ts", "symbol"]).reset_index(drop=True)
    panel.to_parquet(V3_DATA / "panel_1h_dev.parquet", index=False)
    return {"rows": len(panel), "symbols": int(panel["symbol"].nunique()), "new": per_new}


def qa(panel: pd.DataFrame) -> dict:
    fx = panel[panel["symbol"].isin(panel["symbol"].unique()) & panel["symbol"].str.len().eq(6)]  # FX+métaux v2
    grid = pd.DatetimeIndex(sorted(fx["ts"].unique()))
    out = {"grid_fx_hours_dev": len(grid), "per_symbol": {}}
    for s, g in panel.groupby("symbol"):
        gg = g.sort_values("ts")
        first, last = gg["ts"].min(), gg["ts"].max()
        in_span = ((grid >= first) & (grid <= last)).sum()
        out["per_symbol"][s] = {
            "rows_dev": len(g),
            "first": str(first),
            "last": str(last),
            "coverage_dev": round(float(len(g) / max(in_span, 1)), 4),
            "dupes": int(g["ts"].duplicated().sum()),
            "nan_ohlc": int(g[["open", "high", "low", "close"]].isna().any(axis=1).sum()),
            "spread_le0": int((g["spread"] <= 0).sum()),
            "spread_med_bps": round(float(g["spread_bps"].median()), 3),
            "spread_p90_bps": round(float(g["spread_bps"].quantile(0.90)), 3),
            "zero_range_share": round(float((g["high"] == g["low"]).mean()), 4),
        }
    return out


def calendar(panel: pd.DataFrame) -> pd.DataFrame:
    ts = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    idx = ts.tz_convert("UTC")
    df = pd.DataFrame({"ts": ts})
    for name, z in TZ.items():
        loc = idx.tz_convert(z)
        df[f"{name}_hour"] = loc.hour.astype(int)
        df[f"{name}_dow"] = loc.dayofweek.astype(int)
        df[f"{name}_dst"] = np.asarray(loc.map(lambda t: int(bool(t.dst()))), dtype=np.int8)
    df["date_utc"] = ts.normalize()
    df.to_parquet(V3_DATA / "calendar_1h_dev.parquet", index=False)
    return df


def spread_profiles(panel: pd.DataFrame, cal: pd.DataFrame) -> dict:
    p = panel.merge(cal, on="ts", how="left")
    prof = {}
    for s, g in p.groupby("symbol"):
        z = LOCAL_TZ_FOR.get(s, "london")
        h = g[f"{z}_hour"].to_numpy()
        sp = g["spread_bps"].to_numpy()
        rows = {}
        for hh in range(24):
            m = h == hh
            if m.sum() == 0:
                continue
            rows[int(hh)] = {
                "n": int(m.sum()),
                "med": round(float(np.median(sp[m])), 3),
                "p90": round(float(np.quantile(sp[m], 0.90)), 3),
            }
        prof[s] = {"tz": z, "by_hour": rows}

    # --- fixing vs hors fixing (fenêtres : barres couvrant l'heure du fix)
    #   London WMR 16:00 local → barre dont l'heure locale de début = 15
    #   Frankfurt/ECB 16:00 Europe/Berlin → heure locale de début = 15
    #   Tokyo 09:55 Asia/Tokyo → heure locale de début = 9
    fixes = {
        "london_16": ("london", {15, 16}),
        "frankfurt_16": ("berlin", {15, 16}),
        "tokyo_0955": ("tokyo", {9, 10}),
    }
    fix_tbl = {}
    for fname, (z, hours) in fixes.items():
        rows = {}
        for s, g in p.groupby("symbol"):
            h = g[f"{z}_hour"].to_numpy()
            sp = g["spread_bps"].to_numpy()
            m = np.isin(h, list(hours))
            if m.sum() < 100:
                continue
            rows[s] = {
                "n_fix": int(m.sum()),
                "med_fix": round(float(np.median(sp[m])), 3),
                "med_other": round(float(np.median(sp[~m])), 3),
                "ratio_med": round(float(np.median(sp[m]) / np.median(sp[~m])), 3),
                "p90_fix": round(float(np.quantile(sp[m], 0.90)), 3),
                "p90_other": round(float(np.quantile(sp[~m], 0.90)), 3),
            }
        fix_tbl[fname] = rows
    return {"profiles": prof, "fix_vs_other": fix_tbl}


def main() -> int:
    meta = build_panel()
    panel = pd.read_parquet(V3_DATA / "panel_1h_dev.parquet")
    panel["ts"] = pd.to_datetime(panel["ts"], utc=True)
    q = qa(panel)
    cal = calendar(panel)
    sp = spread_profiles(panel, cal)
    save_json("gate1_qa.json", {"build": meta, "qa": q})
    save_json("gate1_spread_profiles.json", sp)
    print("rows", meta["rows"], "symbols", meta["symbols"])
    print("grid fx hours dev", q["grid_fx_hours_dev"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
