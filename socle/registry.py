"""Registre des essais — chaîne de hachage SHA-256 (pré-enregistrement avant évaluation).

Fichier : `registry/trials.jsonl` (une entrée JSON par ligne).
Chaque entrée porte `prev_hash` (hash de l'entrée précédente, ou "GENESIS") et
`hash = sha256(prev_hash + "|" + json_canonique(entrée sans hash/prev_hash))`.
`verify_chain` recalcule toute la chaîne : toute modification d'une ligne la casse.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

GENESIS = "GENESIS"


def _canon(entry: dict) -> str:
    e = {k: v for k, v in entry.items() if k not in ("hash", "prev_hash")}
    return json.dumps(e, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _digest(prev_hash: str, entry: dict) -> str:
    return hashlib.sha256(f"{prev_hash}|{_canon(entry)}".encode()).hexdigest()


def load_chain(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            out.append(json.loads(line))
    return out


def count_trials(path: str | Path) -> int:
    return len(load_chain(path))


def verify_chain(path: str | Path) -> bool:
    entries = load_chain(path)
    prev = GENESIS
    for e in entries:
        if e.get("prev_hash") != prev:
            return False
        if e.get("hash") != _digest(prev, e):
            return False
        prev = e["hash"]
    return True


def preregister(path: str | Path, entry: dict) -> dict:
    """Ajoute une entrée (pré-enregistrement) et renvoie l'enregistrement avec hash."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    entries = load_chain(p)
    prev = entries[-1]["hash"] if entries else GENESIS
    rec = {k: v for k, v in entry.items() if k not in ("hash", "prev_hash")}
    rec["prev_hash"] = prev
    rec["hash"] = _digest(prev, rec)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec
