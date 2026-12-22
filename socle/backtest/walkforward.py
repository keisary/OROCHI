"""Decoupage walk-forward purge avec embargo (indices de lignes)."""
from __future__ import annotations

from typing import Iterator


def purged_splits(n: int, train: int, test: int, embargo: int) -> Iterator[tuple[int, int, int, int]]:
    """Genere (train_start, train_end, test_start, test_end), bornes end-exclusives.

    Le test commence a ``train_end + embargo`` (purge). Chaque fold avance de ``test``.
    """
    if int(train) < 1 or int(test) < 1 or int(embargo) < 0:
        raise ValueError("train >= 1, test >= 1, embargo >= 0 requis")
    n = int(n)
    train = int(train)
    test = int(test)
    embargo = int(embargo)
    start = 0
    while True:
        train_start = start
        train_end = start + train
        test_start = train_end + embargo
        if test_start >= n:
            break
        test_end = min(test_start + test, n)
        yield train_start, train_end, test_start, test_end
        start += test
