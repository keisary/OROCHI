"""Tests du registre d'essais pre-enregistres (chaine de hash)."""
from __future__ import annotations

import json

from socle.registry.trials import count_trials, load_chain, preregister, verify_chain


def test_empty_registry(tmp_path):
    p = tmp_path / "trials.json"
    assert count_trials(p) == 0
    assert verify_chain(p)


def test_preregister_chain(tmp_path):
    p = tmp_path / "trials.json"
    h1 = preregister(p, {"id": "T1", "hypothesis": "momentum 30d"})
    h2 = preregister(p, {"id": "T2", "hypothesis": "carry funding"})
    assert h1 != h2
    assert verify_chain(p)
    assert count_trials(p) == 2
    chain = load_chain(p)
    assert chain["entries"][0]["prev_hash"] == "GENESIS"
    assert chain["entries"][1]["prev_hash"] == h1
    assert chain["last_hash"] == h2


def test_tamper_detected(tmp_path):
    p = tmp_path / "trials.json"
    preregister(p, {"id": "T1", "hypothesis": "a"})
    preregister(p, {"id": "T2", "hypothesis": "b"})
    ch = json.loads(p.read_text(encoding="utf-8"))
    ch["entries"][0]["hypothesis"] = "MODIFIE"
    p.write_text(json.dumps(ch), encoding="utf-8")
    assert verify_chain(p) is False
