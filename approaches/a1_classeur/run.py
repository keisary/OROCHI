#!/usr/bin/env python
"""A1 — Le Classeur : run reproductible.

Usage :
    "$PY" -m approaches.a1_classeur.run --out reports/A1.json
    "$PY" approaches/a1_classeur/run.py --out reports/A1.json

Etapes :
  1. tronque le panel au 2026-05-31 (hold-out 2026-06-01 -> 2026-12-21 JAMAIS touche) ;
  2. pre-enregistre chaque essai dans approaches/a1_classeur/trials.jsonl si absent ;
  3. walk-forward purge train 365 / test 90 / embargo 7, couts 5+1 bps + funding ;
  4. selecrit le meilleur essai (Sharpe OOS, DSR penalise par n_trials) et ecrit le rapport.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a1_classeur.src import pipeline as pl  # noqa: E402
from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"
RESULTS_PATH = HERE / "results.json"


def ensure_preregistered(path: Path) -> int:
    """Pre-enregistre les essais planifies manquants (avant toute evaluation)."""
    known = {e.get("id") for e in load_chain(path).get("entries", [])}
    for t in pl.TRIALS:
        if t["id"] in known:
            continue
        entry = {
            "id": t["id"], "hypothese": t["hypothese"], "features": t["features"],
            "modele": t["modele"], "label": t["label"], "poids": t["poids"],
            "metrique": t["metrique"], "seuil": t["seuil"],
            "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        preregister(path, entry)
    return count_trials(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/A1.json")
    ap.add_argument("--store", default=pl.DATA_ROOT)
    ap.add_argument("--cutoff", default=pl.DEV_CUTOFF)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--min-history", type=int, default=30)
    args = ap.parse_args(argv)

    n_trials = ensure_preregistered(TRIALS_PATH)
    print(f"[A1] n_trials pre-enregistres = {n_trials} (chaine valide: {verify_chain(TRIALS_PATH)})")

    ds = pl.prepare(args.store, cutoff=args.cutoff, top=args.top, min_history=args.min_history)
    print(f"[A1] panel tronque <= {args.cutoff}: {ds.n_rows} lignes, {len(ds.dates)} dates, "
          f"OOS {int(ds.mask.sum())} jours, X={ds.X.shape}")

    score_cache: dict[tuple[str, int], object] = {}
    rows = []
    for t in pl.TRIALS:
        key = (t["model"], int(t["h"]))
        if key not in score_cache:
            score_cache[key] = pl.scores_for(ds, t["model"], int(t["h"]))
        sc = score_cache[key]
        rec = pl.evaluate_trial(ds, t, sc, n_trials=n_trials)
        rows.append(rec)
        print(f"[A1] {rec['id']} {rec['name']:18s} sharpe={rec['sharpe']:.3f} "
              f"t={rec['t']:.2f} dsr={rec['dsr']:.3f} dd={rec['max_drawdown']:.3f} "
              f"x2={rec['sharpe_x2.0']:.3f} turn={rec['turnover']:.3f}")

    best = max(rows, key=lambda r: (r["sharpe"], r["id"] == "A1-E01"))
    verdict, checks = pl.verdict_for(best)
    primary = next(r for r in rows if r["id"] == "A1-E01")
    primary_verdict, primary_checks = pl.verdict_for(primary)

    payload = {
        "approach": "A1",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "sharpe_oos": round(float(best["sharpe"]), 4),
        "t": round(float(best["t"]), 4),
        "dsr": round(float(best["dsr"]), 4),
        "max_dd": round(float(best["max_drawdown"]), 4),
        "sharpe_x2": round(float(best["sharpe_x2.0"]), 4),
        "turnover": round(float(best["turnover"]), 4),
        "best_trial": best["id"],
        "best_config": best["name"],
        "dev_cutoff": args.cutoff,
        "oos_start": str(ds.dates[ds.mask][0]) if ds.mask.any() else None,
        "oos_end": str(ds.dates[ds.mask][-1]) if ds.mask.any() else None,
        "n_oos_days": int(ds.mask.sum()),
        "checks": checks,
        "primary": {"id": primary["id"], "verdict": primary_verdict, "checks": primary_checks,
                    "sharpe_oos": round(float(primary["sharpe"]), 4)},
        "trials": rows,
        "notes": (f"Meilleur essai pre-enregistre {best['id']} ({best['name']}); "
                  f"primaire {primary['id']} -> {primary_verdict}; "
                  f"DSR calcule avec n_trials={n_trials}; hold-out 2026-06-01->2026-12-21 non utilise."),
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    RESULTS_PATH.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[A1] verdict={verdict} (best={best['id']}), primaire={primary_verdict} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
