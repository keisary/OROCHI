"""Tests univers eligible, OOS mask et seuils de verdict."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a4_filtre.src.evaluate import gate_checks, oos_mask
from approaches.a4_filtre.src.panel import eligibility, exclude_last_bar, truncate_dev


def _panel(days=40, symbols=("A", "B", "C"), qv=(100.0, 50.0, 10.0)):
    dates = pd.date_range("2022-01-01", periods=days, freq="D", tz="UTC")
    rows = []
    for d in dates:
        for s, q in zip(symbols, qv):
            rows.append({"ts": d, "symbol": s, "close": 10.0, "high": 11.0,
                         "low": 9.0, "quote_volume": q, "taker_buy_quote": 0.5 * q})
    return pd.DataFrame(rows)


def test_eligibility_top_n_and_min_history_rule():
    panel = _panel(days=40)
    elig = eligibility(panel, top=2, min_history=30, lookback=30)
    # avant 30 jours d'historique : personne
    assert not elig.iloc[:29].to_numpy().any()
    # après : top 2 par volume (A, B) uniquement
    last = elig.iloc[-1]
    assert bool(last["A"]) and bool(last["B"]) and not bool(last["C"])


def test_truncate_dev_excludes_holdout():
    panel = _panel(days=3)
    panel.loc[len(panel)] = {"ts": pd.Timestamp("2026-06-01", tz="UTC"), "symbol": "A",
                             "close": 1.0, "high": 1.0, "low": 1.0,
                             "quote_volume": 1.0, "taker_buy_quote": 1.0}
    dev = truncate_dev(panel, "2026-05-31")
    assert pd.to_datetime(dev["ts"], utc=True).max() <= pd.Timestamp("2026-05-31", tz="UTC")


def test_exclude_last_bar_and_oos_mask():
    panel = _panel(days=400)
    cut, dates = exclude_last_bar(panel)
    assert len(dates) == 399
    mask = oos_mask(len(dates))
    assert mask[:372].sum() == 0  # train 365 + embargo 7
    assert mask.sum() > 0
    assert mask[-1]


def test_gate_checks_all_criteria():
    good = {"sharpe_oos": 0.90, "t": 2.5, "dsr": 0.96, "max_dd": 0.20, "sharpe_x2": 0.85}
    assert all(gate_checks(good).values())
    bad = dict(good, sharpe_x2=0.75)
    assert not all(gate_checks(bad).values())
    bad2 = dict(good, max_dd=0.30)
    assert not all(gate_checks(bad2).values())
    bad3 = dict(good, dsr=0.94)
    assert not all(gate_checks(bad3).values())
