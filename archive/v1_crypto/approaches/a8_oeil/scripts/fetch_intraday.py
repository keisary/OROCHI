#!/usr/bin/env python
"""A8 — telechargement reprenable des klines 5m USDT-M (archives mensuelles Binance).

Source : https://data.binance.vision/data/futures/um/monthly/klines/<SYM>/5m/<SYM>-5m-YYYY-MM.zip
Sortie : D:/OROCHI/data/intraday_a8/
  zips/<SYM>/<SYM>-5m-YYYY-MM.zip     (cache brut)
  bars5m/<SYM>.parquet               (ts, open, high, low, close, volume, quote_volume,
                                      trades, taker_buy_base, taker_buy_quote)
  MANIFEST.json

Univers : top N symboles par volume quote median sur l'annee d'entrainement
(2024-06-01 -> 2025-05-31, panel crypto_1d tronque a <= 2026-05-31, jamais au-dela).
Le script est reprenable : zip deja present et valide -> saute ; parquet deja present
avec le bon nombre de mois -> saute.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
OUT_COLS = ["ts", "open", "high", "low", "close", "volume", "quote_volume",
            "trades", "taker_buy_base", "taker_buy_quote"]
CUTOFF = pd.Timestamp("2026-05-31 23:59:59", tz="UTC")


def month_range(first: str, last: str) -> list[str]:
    a = pd.Period(first, freq="M")
    b = pd.Period(last, freq="M")
    return [str(p) for p in pd.period_range(a, b, freq="M")]


def select_symbols(store_root: str, start: str, end: str, top: int) -> list[str]:
    from socle.data.store import PanelStore
    panel = PanelStore(store_root).read_panel("crypto_1d")
    panel["ts"] = pd.to_datetime(panel["ts"], utc=True)
    panel = panel[panel["ts"] <= CUTOFF]
    w = panel[(panel["ts"] >= pd.Timestamp(start, tz="UTC"))
              & (panel["ts"] <= pd.Timestamp(end, tz="UTC"))]
    g = w.groupby("symbol").agg(n=("ts", "nunique"), qv=("quote_volume", "median"))
    g = g[g["n"] >= 300].sort_values("qv", ascending=False)
    return [str(s) for s in g.index[:top]]


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "orochi-a8/0.1"})
    return s


def _valid_zip(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) >= 1
    except Exception:  # noqa: BLE001
        return False


def download_one(sess: requests.Session, sym: str, interval: str, month: str,
                 zdir: Path, retries: int = 4) -> tuple[str, str, int | None]:
    fp = zdir / sym / f"{sym}-{interval}-{month}.zip"
    fp.parent.mkdir(parents=True, exist_ok=True)
    if fp.exists() and fp.stat().st_size > 0 and _valid_zip(fp):
        return sym, month, fp.stat().st_size
    url = f"{BASE}/{sym}/{interval}/{sym}-{interval}-{month}.zip"
    last = None
    for attempt in range(retries):
        try:
            r = sess.get(url, timeout=60)
            if r.status_code == 404:
                return sym, month, None
            r.raise_for_status()
            buf = io.BytesIO(r.content)
            with zipfile.ZipFile(buf) as z:
                names = z.namelist()
                if not names:
                    return sym, month, None
                z.testzip()
            tmp = fp.with_suffix(".zip.part")
            tmp.write_bytes(r.content)
            tmp.replace(fp)
            return sym, month, len(r.content)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.4 * (2 ** attempt))
    raise RuntimeError(f"download {sym} {month}: {last}")


def parse_month_file(data: bytes, sym: str) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = z.namelist()[0]
        raw = z.read(name)
    head = raw[:200].decode("utf-8", errors="replace").splitlines()[0]
    has_header = head.startswith("open_time")
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None, names=None if has_header else cols)
    df = df.rename(columns={"count": "trades", "taker_buy_volume": "taker_buy_base",
                            "taker_buy_quote_volume": "taker_buy_quote"})
    df["ts"] = pd.to_datetime(pd.to_numeric(df["open_time"]), unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "quote_volume",
              "taker_buy_base", "taker_buy_quote"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["trades"] = pd.to_numeric(df["trades"], errors="coerce").fillna(0).astype("int64")
    return df[OUT_COLS]


def build_symbol(sym: str, months: list[str], interval: str, out_root: Path,
                 zdir: Path) -> dict:
    bdir = out_root / "bars5m"
    bdir.mkdir(parents=True, exist_ok=True)
    fp = bdir / f"{sym}.parquet"
    zips = [zdir / sym / f"{sym}-{interval}-{m}.zip" for m in months]
    present = [p for p in zips if p.exists() and p.stat().st_size > 0]
    if not present:
        return {"symbol": sym, "rows": 0, "months": 0, "first": None, "last": None}
    if fp.exists():
        try:
            old = pd.read_parquet(fp, columns=["ts"])
            if len(old) >= 0 and fp.stat().st_mtime >= max(p.stat().st_mtime for p in present):
                return {"symbol": sym, "rows": int(len(old)),
                        "months": len(present),
                        "first": str(pd.to_datetime(old["ts"]).min()),
                        "last": str(pd.to_datetime(old["ts"]).max()), "cached": True}
        except Exception:  # noqa: BLE001
            pass
    parts = []
    for p in present:
        try:
            parts.append(parse_month_file(p.read_bytes(), sym))
        except Exception as exc:  # noqa: BLE001
            print(f"  parse {sym} {p.name}: {exc}")
    if not parts:
        return {"symbol": sym, "rows": 0, "months": 0, "first": None, "last": None}
    df = pd.concat(parts, ignore_index=True)
    df = df[df["ts"] <= CUTOFF]
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(fp, index=False)
    return {"symbol": sym, "rows": int(len(df)), "months": len(present),
            "first": str(df["ts"].min()), "last": str(df["ts"].max())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="D:/OROCHI/data")
    ap.add_argument("--out", default="D:/OROCHI/data/intraday_a8")
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--first-month", default="2024-06")
    ap.add_argument("--last-month", default="2026-05")
    ap.add_argument("--univ-start", default="2024-06-01")
    ap.add_argument("--univ-end", default="2025-05-31")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--symbols", default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    out = Path(args.out)
    zdir = out / "zips"
    out.mkdir(parents=True, exist_ok=True)
    if args.symbols:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        syms = select_symbols(args.store, args.univ_start, args.univ_end, args.top)
    months = month_range(args.first_month, args.last_month)
    print(f"{len(syms)} symboles x {len(months)} mois ({args.interval}) -> {out}")
    sess = _session()
    ok = 0
    missing = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, sess, s, args.interval, m, zdir): (s, m)
                for s in syms for m in months}
        for fut in as_completed(futs):
            s, m = futs[fut]
            try:
                _, _, size = fut.result()
                if size is None:
                    missing.append(f"{s}:{m}")
                else:
                    ok += 1
            except Exception as exc:  # noqa: BLE001
                missing.append(f"{s}:{m}:{exc}")
    print(f"zips ok={ok} manquants={len(missing)} en {time.time() - t0:.0f}s")
    if missing:
        print("manquants:", missing[:20])

    per = {}
    for s in syms:
        per[s] = build_symbol(s, months, args.interval, out, zdir)
        r = per[s]
        print(f"  {s}: {r['rows']} barres {str(r['first'])[:10]} -> {str(r['last'])[:10]}")
    manifest = {
        "source": "data.binance.vision futures/um monthly klines " + args.interval,
        "interval": args.interval,
        "months": [months[0], months[-1]],
        "cutoff_utc": str(CUTOFF),
        "universe_rule": f"top {args.top} par quote_volume median {args.univ_start}->{args.univ_end}, n>=300",
        "symbols": per,
        "missing": missing,
    }
    mp = out / "MANIFEST.json"
    old = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    old.update({"a8_intraday": manifest})
    mp.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")
    total_rows = sum(v["rows"] for v in per.values())
    print(f"total {total_rows} barres, {len(syms)} symboles en {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
