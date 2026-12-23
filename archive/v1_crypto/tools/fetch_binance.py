#!/usr/bin/env python
"""Telecharge les donnees Binance USDT-M perps -> panels OROCHI (threads + rate limit).

Sorties :
  data/panels/crypto_<interval>.parquet   (ts, symbol, open, high, low, close, volume, ...)
  data/panels/funding_<interval>.parquet  (ts, symbol, funding_rate)  [si interval == '1d']
  data/MANIFEST.json                      (symboles, lignes, first/last, sha256)

Reprenable : chaque symbole est mis en cache dans
``data/_raw_binance/{interval}/{symbol}__bars.parquet`` et ``__funding.parquet``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.data.binance import FAPI, INTERVAL_MS, parse_funding, parse_klines  # noqa: E402
from socle.data.store import PanelStore  # noqa: E402

_local = threading.local()


class Limiter:
    """Token bucket simple : somme des poids sur 60 s <= budget."""

    def __init__(self, budget: float = 1500.0, window: float = 60.0):
        self.budget = float(budget)
        self.window = float(window)
        self._log: list[tuple[float, float]] = []
        self._lock = threading.Lock()

    def acquire(self, weight: float) -> None:
        w = float(weight)
        while True:
            with self._lock:
                now = time.time()
                self._log = [x for x in self._log if now - x[0] < self.window]
                used = sum(x[1] for x in self._log)
                if used + w <= self.budget:
                    self._log.append((now, w))
                    return
                wait = self.window - (now - self._log[0][0]) + 0.01
            time.sleep(min(max(wait, 0.05), 5.0))


def _session():
    import requests  # noqa: PLC0415
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "orochi/0.1"})
        _local.s = s
    return s


def _get_json(url: str, params: dict, limiter: Limiter, weight: float = 1.0,
              retries: int = 4) -> object:
    limiter.acquire(weight)
    last = None
    for attempt in range(retries):
        try:
            r = _session().get(url, params=params, timeout=30)
            data = r.json()
            if isinstance(data, dict) and "code" in data and int(data.get("code", 0)) < 0:
                raise RuntimeError(f"binance error: {data}")
            return data
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.4 * (2 ** attempt))
    raise RuntimeError(f"GET {url} failed: {last}")


def _kl_weight(limit: int) -> int:
    if limit >= 1000:
        return 10
    if limit >= 500:
        return 5
    if limit >= 100:
        return 2
    return 1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _safe(sym: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in sym)


def _to_ms(value) -> int:
    if value is None:
        return int(time.time() * 1000)
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return int(t.timestamp() * 1000)


def fetch_klines_raw(sym: str, interval: str, start_ms: int, limiter: Limiter) -> pd.DataFrame:
    step = INTERVAL_MS[interval]
    start = start_ms
    end = int(time.time() * 1000)
    out: list[list] = []
    while start < end:
        rows = _get_json(f"{FAPI}/fapi/v1/klines", {
            "symbol": sym, "interval": interval, "startTime": start, "endTime": end, "limit": 1500,
        }, limiter, weight=_kl_weight(1500))
        if not rows:
            break
        out.extend(rows)
        if len(rows) < 1500:
            break
        start = int(rows[-1][0]) + step
    return parse_klines(out)


def fetch_funding_raw(sym: str, start_ms: int, limiter: Limiter) -> pd.DataFrame:
    start = start_ms
    end = int(time.time() * 1000)
    out: list[dict] = []
    while start < end:
        rows = _get_json(f"{FAPI}/fapi/v1/fundingRate", {
            "symbol": sym, "startTime": start, "endTime": end, "limit": 1000,
        }, limiter, weight=1)
        if not rows:
            break
        out.extend(rows)
        if len(rows) < 1000:
            break
        start = int(rows[-1]["fundingTime"]) + 1
    return parse_funding(out)


def fetch_all(store_root: str = "data", *, interval: str = "1d", start: str = "2019-01-01",
              symbols: list[str] | None = None, workers: int = 6, budget: float = 1500.0,
              fresh: bool = False) -> dict:
    import requests  # noqa: F401, PLC0415  (verifie la dispo avant de lancer les threads)

    root = Path(store_root)
    raw = root / "_raw_binance" / interval
    raw.mkdir(parents=True, exist_ok=True)
    start_ms = _to_ms(start)

    if symbols is None:
        lim = Limiter(budget=budget)
        data = _get_json(f"{FAPI}/fapi/v1/exchangeInfo", {}, lim, weight=1)
        symbols = sorted(str(s["symbol"]) for s in data.get("symbols", [])
                         if s.get("status") == "TRADING" and s.get("quoteAsset") == "USDT"
                         and s.get("contractType") == "PERPETUAL")
    limiter = Limiter(budget=budget)

    def work(sym: str):
        fp = raw / f"{_safe(sym)}__bars.parquet"
        if fp.exists() and not fresh:
            k = pd.read_parquet(fp)
        else:
            k = fetch_klines_raw(sym, interval, start_ms, limiter)
            if not k.empty:
                k["symbol"] = sym
                k.to_parquet(fp, index=False)
        fa = None
        if interval == "1d":
            fpp = raw / f"{_safe(sym)}__funding.parquet"
            if fpp.exists() and not fresh:
                fa = pd.read_parquet(fpp)
            else:
                f = fetch_funding_raw(sym, start_ms, limiter)
                if f.empty:
                    fa = f
                else:
                    g = f.copy()
                    g["ts"] = g["ts"].dt.floor("D")
                    fa = g.groupby(["ts", "symbol"], as_index=False)["funding_rate"].sum()
                fa.to_parquet(fpp, index=False)
        return sym, k, fa

    parts: list[pd.DataFrame] = []
    funds: list[pd.DataFrame] = []
    per: dict[str, dict] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = {ex.submit(work, s): s for s in symbols}
        for fut in as_completed(futs):
            sym = futs[fut]
            done += 1
            try:
                _, k, fa = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[{done}/{len(symbols)}] {sym}: ERREUR {exc}")
                continue
            if k is not None and not k.empty:
                parts.append(k)
                per[sym] = {"rows": int(len(k)), "first": str(k["ts"].iloc[0]),
                            "last": str(k["ts"].iloc[-1])}
            if fa is not None and not fa.empty:
                funds.append(fa)
            if done % 25 == 0:
                print(f"... {done}/{len(symbols)} symboles (dernier: {sym}, {per.get(sym, {}).get('rows', 0)} barres)")

    if not parts:
        raise SystemExit("aucune donnee recuperee")
    bars = pd.concat(parts, ignore_index=True).sort_values(["ts", "symbol"]).reset_index(drop=True)
    store = PanelStore(store_root)
    p_bars = store.write_panel(f"crypto_{interval}", bars)
    manifest = {
        "source": "binance-fapi",
        "interval": interval,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "start": start,
        "symbols": per,
        "files": {"crypto_" + interval: {"path": str(p_bars), "sha256": _sha256(p_bars),
                                         "rows": int(len(bars))}},
    }
    if interval == "1d" and funds:
        fund = pd.concat(funds, ignore_index=True).sort_values(["ts", "symbol"]).reset_index(drop=True)
        p_fund = store.write_panel("funding_1d", fund)
        manifest["files"]["funding_1d"] = {"path": str(p_fund), "sha256": _sha256(p_fund),
                                           "rows": int(len(fund))}
    mp = root / "MANIFEST.json"
    old = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    old.update({"binance": manifest})
    mp.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data")
    ap.add_argument("--interval", default="1d")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--symbols", default=None, help="liste separee par des virgules (defaut: tous)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget", type=float, default=1500.0, help="poids max par 60 s")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args(argv)
    syms = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    t0 = time.time()
    m = fetch_all(args.store, interval=args.interval, start=args.start, symbols=syms,
                  workers=args.workers, budget=args.budget, fresh=args.fresh)
    print(f"OK {len(m['symbols'])} symboles, {m['files']['crypto_' + args.interval]['rows']} lignes "
          f"en {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
