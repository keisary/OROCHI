"""Helpers de test DUKA : panels synthétiques."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.duka.src.data import DataBundle, build_bundle  # noqa: E402


def make_panel(closes: pd.DataFrame, spread_bps: float | pd.DataFrame = 1.0) -> pd.DataFrame:
    """Panel long synthétique à partir d'une matrice de closes (dates x symboles)."""
    rows = []
    for sym in closes.columns:
        for ts, c in closes[sym].items():
            if not np.isfinite(c):
                continue
            sp_bps = (spread_bps[sym].loc[ts] if isinstance(spread_bps, pd.DataFrame) else spread_bps)
            sp = c * sp_bps / 1e4
            rows.append({
                "ts": ts, "symbol": sym, "open": c, "high": c, "low": c, "close": c,
                "volume": 100.0, "ask_close": c + sp, "spread": sp,
            })
    p = pd.DataFrame(rows)
    p["ts"] = pd.to_datetime(p["ts"], utc=True)
    return p


def make_bundle(closes: pd.DataFrame, spread_bps=1.0) -> DataBundle:
    return build_bundle(make_panel(closes, spread_bps))


def gbm_closes(n_dates: int = 420, n_syms: int = 4, seed: int = 0,
               drift: float = 0.02, vol: float = 0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-01", periods=n_dates, freq="D", tz="UTC")
    r = drift + vol * rng.standard_normal((n_dates, n_syms))
    # tendances lentes pour avoir des signaux stables
    trend = np.cumsum(rng.standard_normal((n_dates, n_syms)) * 0.002, axis=0)
    logp = np.cumsum(r + trend, axis=0) * 10.0
    return pd.DataFrame(100.0 * np.exp(logp), index=idx, columns=[f"S{i}" for i in range(n_syms)])
