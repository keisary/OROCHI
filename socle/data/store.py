"""PanelStore — stockage parquet des panels du socle OROCHI.

Un panel = DataFrame long (une ligne = ts x symbol), stocke dans
``<root>/panels/<name>.parquet``. Lecture avec filtres optionnels (start, end, symbols).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


class PanelStore:
    def __init__(self, root: str | Path = "data"):
        self.root = Path(root)
        self.dir = self.root / "panels"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / f"{name}.parquet"

    def write_panel(self, name: str, df: pd.DataFrame) -> Path:
        p = self.path(name)
        df.to_parquet(p, index=False)
        return p

    def read_panel(self, name: str, start=None, end=None,
                   symbols: Iterable[str] | None = None) -> pd.DataFrame:
        p = self.path(name)
        if not p.exists():
            raise FileNotFoundError(p)
        df = pd.read_parquet(p)
        ts = pd.to_datetime(df["ts"], utc=True)
        mask = pd.Series(True, index=df.index)
        if start is not None:
            mask &= ts >= _ts_utc(start)
        if end is not None:
            mask &= ts <= _ts_utc(end)
        if symbols is not None:
            mask &= df["symbol"].isin(list(symbols))
        return df.loc[mask].reset_index(drop=True)

    def list_panels(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.parquet"))


def _ts_utc(value):
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC")

