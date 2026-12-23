"""Generateur de klines 5m synthetiques pour les tests A8 (hors reseau)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_bars(n_days: int = 5, start: str = "2024-01-01", seed: int = 0,
              freq: str = "5min") -> pd.DataFrame:
    """Klines 5m synthetiques completes (288 barres/jour), colonnes du socle."""
    rng = np.random.default_rng(seed)
    step = pd.Timedelta(freq)
    per_day = int(pd.Timedelta(days=1) / step)
    n = int(n_days * per_day)
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n, freq=freq)
    ret = rng.normal(0.0, 0.001, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.0005, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.0005, n)))
    volume = rng.uniform(5.0, 50.0, n)
    tbr = rng.uniform(0.2, 0.8, n)
    tbb = volume * tbr
    trades = rng.integers(20, 400, n)
    return pd.DataFrame({
        "ts": idx,
        "open": open_, "high": high, "low": low, "close": close,
        "volume": volume,
        "quote_volume": volume * close,
        "trades": trades,
        "taker_buy_base": tbb,
        "taker_buy_quote": tbb * close,
    })
