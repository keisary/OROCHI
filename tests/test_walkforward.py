"""Tests du decoupage walk-forward purge avec embargo."""
from __future__ import annotations

import pytest

from socle.backtest.walkforward import purged_splits


def test_splits_respect_embargo():
    sp = list(purged_splits(100, 40, 20, 5))
    assert len(sp) >= 1
    for ts, te, ss, se in sp:
        assert te == ts + 40
        assert ss == te + 5
        assert se <= 100
        assert se > ss


def test_splits_advance_by_test():
    sp = list(purged_splits(100, 40, 20, 5))
    starts = [s[0] for s in sp]
    assert starts[1] - starts[0] == 20


def test_too_short_returns_empty():
    assert list(purged_splits(30, 40, 10, 5)) == []


def test_bad_args_raise():
    with pytest.raises(ValueError):
        list(purged_splits(100, 0, 10, 0))
    with pytest.raises(ValueError):
        list(purged_splits(100, 10, 0, 0))
    with pytest.raises(ValueError):
        list(purged_splits(100, 10, 10, -1))
