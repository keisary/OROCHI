"""Helper de génération d'un panel synthétique pour les tests A7."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_panel(n_days: int = 140, n_symbols: int = 12, seed: int = 0,
                         start: str = "2023-01-01") -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Panel crypto synthétique (facteur marché + idio, volume, funding)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D", tz="UTC")
    mkt = rng.normal(0.0005, 0.03, size=(n_days, 1))
    beta = rng.uniform(0.5, 1.5, size=(1, n_symbols))
    idio = rng.normal(0.0, 0.02, size=(n_days, n_symbols))
    rets = mkt * beta + idio
    close = 100.0 * np.cumprod(1.0 + rets, axis=0)
    qv = rng.lognormal(mean=10.0, sigma=0.5, size=(n_days, n_symbols))
    symbols = [f"S{i:02d}USDT" for i in range(n_symbols)]
    rows = []
    for j, sym in enumerate(symbols):
        rows.append(pd.DataFrame({
            "ts": dates,
            "symbol": sym,
            "open": close[:, j],
            "high": close[:, j] * 1.01,
            "low": close[:, j] * 0.99,
            "close": close[:, j],
            "volume": qv[:, j] / 100.0,
            "quote_volume": qv[:, j],
            "trades": 100,
            "taker_buy_base": 1.0,
            "taker_buy_quote": 100.0,
            "funding": rng.normal(0.0001, 0.0005, size=n_days),
        }))
    panel = pd.concat(rows, ignore_index=True)
    return panel, pd.DatetimeIndex(dates)
