"""Test registre d'essais pre-enregistres (chaine de hash)."""
from __future__ import annotations

import json

from socle.registry.trials import count_trials, load_chain, preregister, verify_chain


def test_preregister_chain_integrity_and_count(tmp_path):
    path = tmp_path / "trials.jsonl"
    assert count_trials(path) == 0
    assert verify_chain(path) is True
    h1 = preregister(path, {"id": "T-E01", "hypothese": "h1", "seuil": 0.8})
    h2 = preregister(path, {"id": "T-E02", "hypothese": "h2", "seuil": 0.8})
    assert h1 != h2 and len(h1) == 64
    assert count_trials(path) == 2
    assert verify_chain(path) is True
    chain = load_chain(path)
    assert chain["entries"][1]["prev_hash"] == h1
    # falsification -> chaine invalide
    chain["entries"][0]["seuil"] = 0.1
    path.write_text(json.dumps(chain), encoding="utf-8")
    assert verify_chain(path) is False
