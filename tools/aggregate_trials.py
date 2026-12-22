#!/usr/bin/env python
"""Agrege les registres d'essais des approches dans registry/trials.jsonl.

Pour chaque approaches/<aN>/trials.jsonl : verifie la chaine, recopie ses entrees
(avec le champ `approach` et `source_hash`) dans une chaine unique registry/trials.jsonl,
et ecrit registry/TRIALS_SUMMARY.md (n_trials par approche + total).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402


def main() -> int:
    out = ROOT / "registry" / "trials.jsonl"
    if out.exists():
        out.unlink()
    rows = []
    total_src = 0
    for p in sorted((ROOT / "approaches").glob("*/trials.jsonl")):
        approach = p.parent.name
        ok = verify_chain(p)
        ch = load_chain(p)
        entries = ch.get("entries", [])
        for e in entries:
            ee = {k: v for k, v in e.items() if k not in ("prev_hash", "hash")}
            ee["approach"] = approach
            ee["source_hash"] = e.get("hash")
            preregister(out, ee)
        total_src += len(entries)
        rows.append({"approach": approach, "n_trials": len(entries), "chain_ok": bool(ok),
                     "last_hash": ch.get("last_hash")})
    total_out = count_trials(out)
    md = ["# OROCHI — registre des essais (agrege)", "",
          f"Total n_trials = **{total_src}** (chaines source) ; entrees copiees = {total_out} ; "
          f"chaine agregee valide = {verify_chain(out)}", "",
          "| approche | n_trials | chaine OK | last_hash |", "|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['approach']} | {r['n_trials']} | {r['chain_ok']} | `{str(r['last_hash'])[:16]}…` |")
    md.append(f"| **TOTAL** | **{total_src}** | | |")
    (ROOT / "registry" / "TRIALS_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "registry" / "trials_summary.json").write_text(
        json.dumps({"total_n_trials": total_src, "approaches": rows}, indent=1), encoding="utf-8")
    print(f"OK total n_trials={total_src} ({len(rows)} approches) ; chaine agregee valide={verify_chain(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
