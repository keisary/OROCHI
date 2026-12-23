"""DukascopyStore — lit les donnees Dukascopy deja telechargees par SKULD.

Arborescence attendue : ``<root>/<tf>/<CODE>/<side>.parquet`` (index UTC,
colonnes open, high, low, close, volume). On expose un panel normalise
(ts, symbol, open, high, low, close, volume) ou symbol = code sans tiret.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_ROOT = "D:/SKULD/data/bars"


class DukascopyStore:
    def __init__(self, root: str | Path = DEFAULT_ROOT):
        self.root = Path(root)

    def codes(self, tf: str = "1d") -> list[str]:
        d = self.root / tf
        if not d.exists():
            return []
        return sorted(p.name for p in d.iterdir() if p.is_dir())

    def bars(self, code: str, tf: str = "1d", side: str = "bid") -> pd.DataFrame:
        p = self.root / tf / code / f"{side}.parquet"
        if not p.exists():
            raise FileNotFoundError(p)
        df = pd.read_parquet(p).reset_index()
        ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
        out = pd.DataFrame({
            "ts": pd.to_datetime(df[ts_col], utc=True),
            "symbol": str(code).replace("-", ""),
            "open": df["open"].astype(float),
            "high": df["high"].astype(float),
            "low": df["low"].astype(float),
            "close": df["close"].astype(float),
            "volume": df["volume"].astype(float),
        })
        return out.sort_values("ts").reset_index(drop=True)
