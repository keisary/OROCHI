"""Fixtures A8 — chemins d'import et generateur de klines 5m synthetiques."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
APPROACH = HERE.parent
ROOT = APPROACH.parents[1]
for p in (str(ROOT), str(APPROACH), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from _helpers import make_bars  # noqa: E402


@pytest.fixture
def bars():
    return make_bars(5, seed=7)
