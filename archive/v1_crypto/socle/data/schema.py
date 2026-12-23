"""Schema du panel OROCHI (une ligne = ts x symbol).

Colonnes canoniques d'un panel : ts, symbol, open, high, low, close, volume, funding
(les colonnes absentes sont tolerees, sauf les REQUIRED).
"""
from __future__ import annotations

import pandas as pd

PANEL_COLS = ["ts", "symbol", "open", "high", "low", "close", "volume", "funding"]
REQUIRED = ["ts", "symbol", "close"]


def validate_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Valide et normalise un panel : ts UTC, tri (ts, symbol), index reset."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"panel missing columns: {missing}")
    out = df.copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    return out.sort_values(["ts", "symbol"]).reset_index(drop=True)
