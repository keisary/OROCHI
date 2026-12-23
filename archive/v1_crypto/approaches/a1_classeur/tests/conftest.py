"""Donnees synthetiques pour les tests A1 (aucune dependance au panel reel)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_panel(n_symbols: int = 12, n_days: int = 420, seed: int = 7,
               start: str = "2020-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n_days, freq="D", tz="UTC")
    mkt = rng.normal(0.0005, 0.025, n_days)
    rows = []
    for j in range(n_symbols):
        ret = 0.4 * mkt + rng.normal(0.0, 0.035, n_days)
        close = 100.0 * np.cumprod(1.0 + ret)
        open_ = np.r_[close[0], close[:-1]]
        spread = rng.uniform(0.001, 0.02, n_days)
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread)
        vol = np.exp(rng.normal(12.0, 1.0, n_days))
        qv = close * vol
        trades = rng.integers(100, 5000, n_days).astype(float)
        tb = vol * rng.uniform(0.3, 0.7, n_days)
        fund = rng.normal(0.0001, 0.0003, n_days)
        sym = f"SYM{j:02d}USDT"
        for i in range(n_days):
            rows.append((ts[i], sym, open_[i], high[i], low[i], close[i], vol[i], qv[i],
                         trades[i], tb[i], tb[i] * close[i], fund[i]))
    cols = ["ts", "symbol", "open", "high", "low", "close", "volume", "quote_volume",
            "trades", "taker_buy_base", "taker_buy_quote", "funding"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture(scope="session")
def panel() -> pd.DataFrame:
    return make_panel()
