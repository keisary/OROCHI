"""Registre d'essais pre-enregistres OROCHI (chaine de hash SHA-256).

Un essai doit etre ecrit ici AVANT de lancer le run (hypothese, features,
modele, metrique, seuil, date). Chaque entree porte ``prev_hash`` et ``hash`` ;
``verify_chain`` detecte toute modification a posteriori.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def load_chain(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"last_hash": "GENESIS", "entries": []}
    return json.loads(p.read_text(encoding="utf-8"))


def preregister(path: str | Path, entry: dict[str, Any]) -> str:
    """Ajoute ``entry`` a la chaine ; retourne le hash de l'entree."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    chain = load_chain(p)
    prev = str(chain.get("last_hash", "GENESIS"))
    e = dict(entry)
    e["prev_hash"] = prev
    e["hash"] = hashlib.sha256((prev + "|" + _canon(e)).encode("utf-8")).hexdigest()
    chain.setdefault("entries", []).append(e)
    chain["last_hash"] = e["hash"]
    p.write_text(json.dumps(chain, indent=1, ensure_ascii=False), encoding="utf-8")
    return e["hash"]


def verify_chain(path: str | Path) -> bool:
    chain = load_chain(path)
    entries = chain.get("entries", [])
    prev = "GENESIS"
    for e in entries:
        if e.get("prev_hash") != prev:
            return False
        copy = {k: v for k, v in e.items() if k != "hash"}
        h = hashlib.sha256((prev + "|" + _canon(copy)).encode("utf-8")).hexdigest()
        if h != e.get("hash"):
            return False
        prev = str(e["hash"])
    return (not entries) or prev == chain.get("last_hash")


def count_trials(path: str | Path) -> int:
    return len(load_chain(path).get("entries", []))
