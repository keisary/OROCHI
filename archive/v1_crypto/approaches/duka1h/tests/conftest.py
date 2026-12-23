"""Fixtures DUKA1H : panel synthétique rapide + panel réel DEV (chargé une fois)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.duka1h.src.data import WidePanel, load_wide


def make_synthetic(symbols=("USA500.IDXUSD",), days: int = 60, seed: int = 0,
                   start: str = "2020-01-01", vol: float = 0.002) -> WidePanel:
    ts = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    n = len(ts)
    cols = {}
    for s in symbols:
        cols[s] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, vol, n)))
    close = pd.DataFrame(cols, index=ts)
    op = close.shift(1)
    op.iloc[0] = close.iloc[0]
    open_ = op * (1.0 + rng.normal(0.0, vol * 0.05, (n, len(symbols))))
    open_ = pd.DataFrame(open_, index=ts, columns=close.columns)
    ret = close.pct_change().fillna(0.0)
    valid = pd.DataFrame(True, index=ts, columns=close.columns)
    spread = pd.Series({s: 2.5 for s in close.columns})
    return WidePanel(ts=pd.DatetimeIndex(ts), symbols=list(close.columns), close_ff=close,
                     open_=open_, ret=ret, valid=valid, spread_bps=spread, n_rows=n * len(symbols))


@pytest.fixture(scope="module")
def synthetic() -> WidePanel:
    return make_synthetic(symbols=("USA500.IDXUSD", "DEU.IDXEUR"), days=60, seed=1)


@pytest.fixture(scope="module")
def real_wide() -> WidePanel:
    return load_wide()
