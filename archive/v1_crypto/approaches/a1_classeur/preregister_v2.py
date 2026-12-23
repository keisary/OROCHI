"""Pre-enregistrement des essais v2 A1 (AVANT toute evaluation OOS).

Usage :
    "$PY" -m approaches.a1_classeur.preregister_v2 --ids A1-E05 A1-E06 A1-E07 A1-E08
    "$PY" -m approaches.a1_classeur.preregister_v2 --all

Chaque entree porte la config machine canonique (``config``) ; run.py refuse
d'evaluer un essai dont la config codee differe de la config pre-enregistree.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a1_classeur.src.trials_v2 import TRIALS_V2  # noqa: E402
from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"


def canonical(cfg: dict) -> dict:
    return json.loads(json.dumps(cfg, sort_keys=True))


def register(trials: list[dict], path: Path = TRIALS_PATH) -> list[str]:
    chain = load_chain(path)
    known = {e["id"]: e for e in chain.get("entries", [])}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    added = []
    for t in trials:
        cfg = canonical(t["cfg"])
        if t["id"] in known:
            if "config" in known[t["id"]] and known[t["id"]]["config"] != cfg:
                raise SystemExit(f"{t['id']} deja pre-enregistre avec une AUTRE config — "
                                 f"interdit de modifier un essai pre-enregistre")
            print(f"[skip] {t['id']} deja pre-enregistre")
            continue
        entry = {"id": t["id"], "hypothese": t["hypothese"], "features": t["features"],
                 "modele": t["modele"], "label": t["label"], "poids": t["poids"],
                 "metrique": t.get("metrique", "sharpe_net_oos"), "seuil": t.get("seuil", 0.8),
                 "config": cfg, "date_utc": now}
        preregister(path, entry)
        added.append(t["id"])
    return added


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--trials", default=str(TRIALS_PATH))
    args = ap.parse_args(argv)
    path = Path(args.trials)
    by_id = {t["id"]: t for t in TRIALS_V2}
    if args.all or not args.ids:
        trials = list(TRIALS_V2)
    else:
        missing = [i for i in args.ids if i not in by_id]
        if missing:
            raise SystemExit(f"ids inconnus: {missing}")
        trials = [by_id[i] for i in args.ids]
    added = register(trials, path)
    print(f"[A1] ajoutes: {added} ; n_trials={count_trials(path)} ; chaine_valide={verify_chain(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
