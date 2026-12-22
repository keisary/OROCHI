import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def fng_series() -> pd.Series:
    idx = pd.date_range("2023-01-01", "2024-12-31", freq="D", tz="UTC")
    rng = np.random.default_rng(0)
    vals = 50.0 + 20.0 * np.sin(np.arange(len(idx)) / 30.0) + rng.normal(0, 5, len(idx))
    vals = np.clip(vals, 5, 95)
    return pd.Series(vals, index=idx, name="fng_value")


@pytest.fixture
def bar_dates() -> pd.DatetimeIndex:
    return pd.date_range("2023-06-01", "2024-12-31", freq="D", tz="UTC")
