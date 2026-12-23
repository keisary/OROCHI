"""Adaptateur Binance USDT-M perpetual futures (API publique, sans cle).

Endpoints publics utilises :
- /fapi/v1/exchangeInfo  -> liste des perps USDT en statut TRADING
- /fapi/v1/klines        -> klines (max 1500 par appel)
- /fapi/v1/fundingRate   -> historique des funding (max 1000 par appel)
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from typing import Any

import pandas as pd

FAPI = "https://fapi.binance.com"

INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

KLINE_COLS = [
    "open_ms", "open", "high", "low", "close", "volume", "close_ms",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
KLINE_OUT = [
    "ts", "open", "high", "low", "close", "volume", "quote_volume",
    "trades", "taker_buy_base", "taker_buy_quote",
]


def _to_ms(value: Any, default: int = 0) -> int:
    if value is None:
        return int(default)
    if isinstance(value, (int, float)):
        return int(value)
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return int(t.timestamp() * 1000)


def _get_json(url: str, params: dict[str, Any] | None = None, *, retries: int = 4,
              timeout: int = 30, sleep: float = 0.05) -> Any:
    qs = urllib.parse.urlencode(params or {})
    full = f"{url}?{qs}" if qs else url
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": "orochi/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and "code" in data and int(data["code"]) < 0:
                raise RuntimeError(f"binance error: {data}")
            time.sleep(sleep)
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"GET {full} failed: {last_err}")


def parse_klines(rows: list[list]) -> pd.DataFrame:
    """Convertit la reponse brute /fapi/v1/klines en DataFrame."""
    if not rows:
        return pd.DataFrame(columns=KLINE_OUT)
    df = pd.DataFrame(rows, columns=KLINE_COLS)
    df["ts"] = pd.to_datetime(df["open_ms"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "quote_volume",
              "taker_buy_base", "taker_buy_quote"):
        df[c] = df[c].astype(float)
    df["trades"] = df["trades"].astype(int)
    return df[KLINE_OUT].reset_index(drop=True)


def parse_funding(rows: list[dict]) -> pd.DataFrame:
    """Convertit la reponse brute /fapi/v1/fundingRate en DataFrame."""
    if not rows:
        return pd.DataFrame(columns=["ts", "symbol", "funding_rate", "mark_price"])
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["funding_rate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df["mark_price"] = pd.to_numeric(df.get("markPrice"), errors="coerce")
    df = df.dropna(subset=["funding_rate"])
    return df[["ts", "symbol", "funding_rate", "mark_price"]].reset_index(drop=True)


class BinanceAdapter:
    """Acces aux donnees publiques Binance USDT-M perps."""

    def __init__(self, base: str = FAPI, pause: float = 0.05):
        self.base = base.rstrip("/")
        self.pause = float(pause)

    def list_perp_symbols(self) -> list[str]:
        data = _get_json(f"{self.base}/fapi/v1/exchangeInfo", sleep=self.pause)
        out: list[str] = []
        for s in data.get("symbols", []):
            if (s.get("status") == "TRADING"
                    and s.get("quoteAsset") == "USDT"
                    and s.get("contractType") == "PERPETUAL"):
                out.append(str(s["symbol"]))
        return sorted(out)

    def fetch_klines(self, symbol: str, interval: str = "1d",
                     start: Any = "2019-01-01", end: Any = None) -> pd.DataFrame:
        if interval not in INTERVAL_MS:
            raise ValueError(f"interval inconnu: {interval}")
        step = INTERVAL_MS[interval]
        start_ms = _to_ms(start, 0)
        end_ms = _to_ms(end, int(time.time() * 1000))
        out: list[list] = []
        while start_ms < end_ms:
            rows = _get_json(f"{self.base}/fapi/v1/klines", {
                "symbol": symbol, "interval": interval,
                "startTime": start_ms, "endTime": end_ms, "limit": 1500,
            }, sleep=self.pause)
            if not rows:
                break
            out.extend(rows)
            if len(rows) < 1500:
                break
            start_ms = int(rows[-1][0]) + step
        return parse_klines(out)

    def fetch_funding(self, symbol: str, start: Any = None, end: Any = None) -> pd.DataFrame:
        start_ms = _to_ms(start, 0)
        end_ms = _to_ms(end, int(time.time() * 1000))
        out: list[dict] = []
        while start_ms < end_ms:
            rows = _get_json(f"{self.base}/fapi/v1/fundingRate", {
                "symbol": symbol, "startTime": start_ms, "endTime": end_ms, "limit": 1000,
            }, sleep=self.pause)
            if not rows:
                break
            out.extend(rows)
            if len(rows) < 1000:
                break
            start_ms = int(rows[-1]["fundingTime"]) + 1
        return parse_funding(out)
