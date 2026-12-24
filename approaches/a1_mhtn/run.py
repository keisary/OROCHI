#!/usr/bin/env python
"""A1 MHTN — lanceur d'un essai : pré-enregistrement dans le registre SHA-256, puis
évaluation walk-forward purgée sur DEV et écriture du rapport.

Usage :
  .venv/Scripts/python.exe -m approaches.a1_mhtn.run --trial A1-E01
  .venv/Scripts/python.exe -m approaches.a1_mhtn.run --list
  .venv/Scripts/python.exe -m approaches.a1_mhtn.run --trial A1-E01 --smoke 2   # test pipeline (1 fold)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a1_mhtn.configs import TRIALS  # noqa: E402
from approaches.a1_mhtn.src.dataset import load_panel  # noqa: E402
from approaches.a1_mhtn.src.evaluate import load_closes, run_walkforward  # noqa: E402
from socle.registry import count_trials, load_chain, preregister, verify_chain  # noqa: E402

REGISTRY = ROOT / "registry" / "trials.jsonl"
OUT = ROOT / "reports" / "A1"
SUMMARY = ROOT / "reports" / "A1-MHTN.json"


def ensure_preregistered(trial_id: str, cfg: dict) -> dict:
    if not verify_chain(REGISTRY):
        raise RuntimeError("registre invalide (verify_chain False)")
    for e in load_chain(REGISTRY):
        if e.get("id") == trial_id and e.get("approach") == "A1-MHTN":
            return e
    entry = {
        "id": trial_id,
        "approach": "A1-MHTN",
        "tf": cfg["tf"],
        "config": cfg,
        "registered_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return preregister(REGISTRY, entry)


def rebuild_summary() -> None:
    trials = {}
    for f in sorted(OUT.glob("A1-*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        trials[d["trial"]] = {
            "tf": d["config"]["tf"],
            "metrics": d["metrics"],
            "registry_hash": d["registry_hash"],
            "n_trials": d["n_trials"],
            "seconds": d.get("seconds"),
        }
    SUMMARY.write_text(
        json.dumps({"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"), "trials": trials}, indent=1),
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    if args.list:
        for k, v in TRIALS.items():
            print(k, v)
        return 0
    if not args.trial or args.trial not in TRIALS:
        ap.error("--trial doit être un ID de approaches/a1_mhtn/configs.py")

    torch.set_num_threads(8)
    cfg = dict(TRIALS[args.trial])
    t0 = time.time()
    panel = load_panel(cfg["tf"])
    closes, spread = load_closes(cfg["tf"])
    print(f"[{args.trial}] panel {cfg['tf']} chargé : {len(panel.dates)} dates, {time.time() - t0:.1f}s", flush=True)

    if args.smoke:
        res = run_walkforward(panel, closes, spread, cfg, n_trials=1, max_folds=args.smoke)
        print("SMOKE", json.dumps(res["metrics"], indent=1))
        print("seconds", round(time.time() - t0, 1))
        return 0

    entry = ensure_preregistered(args.trial, cfg)
    n_trials = count_trials(REGISTRY)
    res = run_walkforward(panel, closes, spread, cfg, n_trials=n_trials)
    secs = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {
        "trial": args.trial,
        "registry_hash": entry["hash"],
        "config": cfg,
        "n_trials": n_trials,
        "metrics": res["metrics"],
        "folds": res["folds"],
        "history": res["history"],
        "seconds": round(secs, 1),
    }
    (OUT / f"{args.trial}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    rebuild_summary()
    m = res["metrics"]
    print(
        f"[{args.trial}] Sharpe {m['sharpe']:.3f} t {m['t_stat']:.2f} DSR {m['dsr']:.3f} "
        f"maxDD {m['max_drawdown']:.3f} total {m['total_return']:.4f} x2 {m['sharpe_x2']:.3f} "
        f"| {secs:.0f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
