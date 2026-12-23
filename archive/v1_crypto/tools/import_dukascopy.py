#!/usr/bin/env python
"""Importe les donnees Dukascopy (deja telechargees par SKULD) dans un panel OROCHI.

Lit ``D:/SKULD/data/bars/<tf>/<CODE>/{bid,ask}.parquet`` (93 instruments, 2003 ->)
et ecrit ``data/panels/duka_<tf>.parquet`` :
colonnes ts, symbol, open, high, low, close (bid), volume, ask_close, spread.

Usage :
    python tools/import_dukascopy.py --tf 1d
    python tools/import_dukascopy.py --tf 1h --codes EUR-USD,XAU-USD
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.data.dukascopy import DukascopyStore  # noqa: E402
from socle.data.store import PanelStore  # noqa: E402

DEFAULT_DUKA_ROOT = "D:/SKULD/data/bars"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def import_dukascopy(store_root: str = "data", *, tf: str = "1d",
                     duka_root: str = DEFAULT_DUKA_ROOT,
                     codes: list[str] | None = None) -> dict:
    ds = DukascopyStore(duka_root)
    all_codes = ds.codes(tf)
    use = codes or all_codes
    parts = []
    per = {}
    for code in use:
        bid = ds.bars(code, tf=tf, side="bid")
        try:
            ask = ds.bars(code, tf=tf, side="ask")
        except FileNotFoundError:
            ask = None
        df = bid.copy()
        if ask is not None:
            df = df.merge(ask[["ts", "close"]].rename(columns={"close": "ask_close"}),
                          on="ts", how="left")
            df["spread"] = df["ask_close"] - df["close"]
        else:
            df["ask_close"] = pd.NA
            df["spread"] = pd.NA
        parts.append(df)
        per[code] = {"rows": int(len(df)), "first": str(df["ts"].iloc[0]),
                     "last": str(df["ts"].iloc[-1])}
    if not parts:
        raise SystemExit("aucun instrument Dukascopy")
    panel = pd.concat(parts, ignore_index=True).sort_values(["ts", "symbol"]).reset_index(drop=True)
    store = PanelStore(store_root)
    path = store.write_panel(f"duka_{tf}", panel)
    manifest = {
        "source": f"dukascopy (SKULD bars {tf})",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "codes": per,
        "files": {f"duka_{tf}": {"path": str(path), "sha256": _sha256(path),
                                  "rows": int(len(panel))}},
    }
    mp = Path(store_root) / "MANIFEST.json"
    old = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    old.update({"dukascopy": manifest})
    mp.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data")
    ap.add_argument("--tf", default="1d")
    ap.add_argument("--codes", default=None, help="liste separee par des virgules (defaut: tous)")
    ap.add_argument("--duka-root", default=DEFAULT_DUKA_ROOT)
    args = ap.parse_args(argv)
    codes = [c.strip() for c in args.codes.split(",")] if args.codes else None
    m = import_dukascopy(args.store, tf=args.tf, duka_root=args.duka_root, codes=codes)
    f = m["files"][f"duka_{args.tf}"]
    print(f"OK duka_{args.tf}: {len(m['codes'])} instruments, {f['rows']} lignes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
