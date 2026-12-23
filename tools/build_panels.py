#!/usr/bin/env python
"""Construit les panneaux FX 1h et 4h (prix mid) à partir des barres Dukascopy de SKULD.

Source  : D:/SKULD/data/bars/<tf>/<CODE>/{bid,ask}.parquet  (index timestamp UTC, OHLCV)
Sortie  : D:/OROCHI/data/panels/fx_1h.parquet, fx_4h.parquet
Colonnes: ts, symbol, open, high, low, close, volume, bid_close, ask_close, spread, spread_bps
          open..close = mid = (bid + ask) / 2
          volume      = volume bid (Dukascopy = ticks)
          spread      = ask_close - bid_close ; spread_bps = spread / close * 1e4

Période pré-enregistrée : ts <= 2026-12-18 23:59:59 UTC (fin de la période)

Usage : PY="...python-3.14.9..."; "$PY" tools/build_panels.py
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DUKA = Path("D:/SKULD/data/bars")
OUT_DIR = ROOT / "data" / "panels"
# 4h Dukascopy avant 2015 = degrade (zero-range massif, 15-24 instruments) -> ecarte
START = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")
END = pd.Timestamp("2026-12-18 23:59:59", tz="UTC")

CODES = [
    "EUR-USD",
    "USD-JPY",
    "GBP-USD",
    "EUR-JPY",
    "USD-CHF",
    "EUR-CHF",
    "USD-CAD",
    "GBP-JPY",
    "AUD-USD",
    "EUR-GBP",
    "EUR-AUD",
    "AUD-JPY",
    "EUR-CAD",
    "NZD-USD",
    "CHF-JPY",
    "CAD-JPY",
    "USD-SGD",
    "GBP-CHF",
    "GBP-AUD",
    "GBP-CAD",
    "AUD-CAD",
    "AUD-NZD",
    "EUR-NZD",
    "XAU-USD",
    "XAG-USD",
]


def _load(tf: str, code: str, side: str) -> pd.DataFrame | None:
    p = DUKA / tf / code / f"{side}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df.index = pd.to_datetime(df.index, utc=True)
    df.index.name = "ts"
    return df.sort_index()


def build_one(tf: str, code: str) -> tuple[pd.DataFrame, int] | None:
    bid = _load(tf, code, "bid")
    ask = _load(tf, code, "ask")
    if bid is None or ask is None:
        return None
    both = bid.join(ask, lsuffix="_b", rsuffix="_a", how="inner")
    both = both[(both.index >= START) & (both.index <= END)]
    if len(both) == 0:
        return None
    out = pd.DataFrame(index=both.index)
    out["symbol"] = code.replace("-", "")
    for c in ("open", "high", "low", "close"):
        out[c] = (both[f"{c}_b"] + both[f"{c}_a"]) / 2.0
    out["volume"] = both["volume_b"]
    out["bid_close"] = both["close_b"]
    out["ask_close"] = both["close_a"]
    out["spread"] = out["ask_close"] - out["bid_close"]
    out["spread_bps"] = out["spread"] / out["close"] * 1e4
    n_bad = int((out["spread"] <= 0).sum())
    out = out[out["spread"] > 0]
    out = out.reset_index().rename(columns={"index": "ts"})
    return out[
        ["ts", "symbol", "open", "high", "low", "close", "volume", "bid_close", "ask_close", "spread", "spread_bps"]
    ], n_bad


def build(tf: str) -> tuple[pd.DataFrame, dict]:
    parts, per = [], {}
    for code in CODES:
        res = build_one(tf, code)
        if res is None:
            per[code] = {"rows": 0, "status": "missing_bid_or_ask"}
            continue
        d, nb = res
        parts.append(d)
        per[code] = {
            "rows": len(d),
            "first": str(d["ts"].min()),
            "last": str(d["ts"].max()),
            "dropped_spread_nonpos": nb,
        }
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.sort_values(["ts", "symbol"]).reset_index(drop=True)
    return panel, per


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["1h", "4h"])
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "Dukascopy via SKULD bars (bid+ask)",
        "end": str(END),
        "panels": {},
    }
    for tf in args.tf:
        panel, per = build(tf)
        path = OUT_DIR / f"fx_{tf}.parquet"
        panel.to_parquet(path, index=False)
        manifest["panels"][f"fx_{tf}"] = {
            "path": str(path),
            "rows": len(panel),
            "symbols": int(panel["symbol"].nunique()),
            "per_code": per,
        }
        print(f"{tf}: {len(panel):,} lignes, {panel['symbol'].nunique()} symboles -> {path}")
    (OUT_DIR / "MANIFEST_FX.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
