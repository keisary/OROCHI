"""Test du registre d'essais A3 : chaine de hash valide, essais preregistes, hold-out non utilise."""
from __future__ import annotations

import pandas as pd

from approaches.a3_trend.src.features import DEV_END
from socle.registry.trials import count_trials, load_chain, verify_chain

TRIALS = "approaches/a3_trend/trials.jsonl"


def test_trials_chain_valid_and_nonempty():
    assert count_trials(TRIALS) >= 1
    assert verify_chain(TRIALS) is True
    ids = [e["id"] for e in load_chain(TRIALS)["entries"]]
    assert "A3-E01" in ids
    for e in load_chain(TRIALS)["entries"]:
        assert e["metrique"] == "sharpe_net_oos"
        assert e["seuil"] == 0.8
        assert "2026-05-31" in e.get("holdout", "")


def test_dev_end_before_holdout():
    assert DEV_END == pd.Timestamp("2026-05-31", tz="UTC")
    assert DEV_END < pd.Timestamp("2026-06-01", tz="UTC")
