#!/usr/bin/env python
"""A1 — Le Classeur (deep v2) : run reproductible.

Usage :
    "$PY" -m approaches.a1_classeur.run --out reports/A1.json
    "$PY" approaches/a1_classeur/run.py --out reports/A1.json --ids A1-E05 A1-E06

Etapes :
  1. verifie que chaque essai a evaluer est PRE-ENREGISTRE dans trials.jsonl avec la
     config canonique identique a celle codee dans src/trials_v2.py (sinon erreur) ;
  2. tronque le panel au 2026-05-31 (hold-out 2026-06-01 -> 2026-12-21 JAMAIS lu) ;
  3. construit les features v2, walk-forward purge 365/90/7, scores LGBM/MLP/Ridge ou
     nested (selection d'hyperparametres DANS le train), >= 1 seed ;
  4. poids v2 (rangs, rebalance R, bande, plafond, hedge beta, vol targeting) ;
  5. juge COMMON (couts 5+1 bps + funding, metriques socle, DSR sur n_trials cumule) ;
  6. ecrit reports/A1.json (schema COMMON + essais), results_v2.json.

Les scores par config sont caches en parquet dans approaches/a1_classeur/cache/
(gitignore) ; --no-cache force le recalcul complet.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a1_classeur.src import pipeline_v2 as p2  # noqa: E402
from approaches.a1_classeur.src.features import DATA_ROOT, DEV_CUTOFF  # noqa: E402
from approaches.a1_classeur.src.trials_v2 import TRIALS_V2  # noqa: E402
from socle.registry.trials import count_trials, load_chain, verify_chain  # noqa: E402

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"
RESULTS_PATH = HERE / "results_v2.json"
V0_RESULTS_PATH = HERE / "results.json"


def canonical(cfg: dict) -> dict:
    return json.loads(json.dumps(cfg, sort_keys=True))


def check_preregistered(trials: list[dict], path: Path = TRIALS_PATH) -> int:
    """Refuse d'evaluer un essai absent ou dont la config differe du pre-enregistre."""
    chain = load_chain(path)
    if not verify_chain(path):
        raise SystemExit("chaine trials.jsonl INVALIDE")
    by_id = {e["id"]: e for e in chain.get("entries", [])}
    missing, mismatch = [], []
    for t in trials:
        e = by_id.get(t["id"])
        if e is None:
            missing.append(t["id"])
        elif e.get("config") != canonical(t["cfg"]):
            mismatch.append(t["id"])
    if missing:
        raise SystemExit(f"essais non pre-enregistres: {missing} — lancer preregister_v2.py AVANT")
    if mismatch:
        raise SystemExit(f"config codee != config pre-enregistree pour: {mismatch}")
    return count_trials(path)


def _merge_results(rows: list[dict], path: Path = RESULTS_PATH) -> list[dict]:
    old: dict[str, dict] = {}
    if path.exists():
        try:
            for r in json.loads(path.read_text(encoding="utf-8")):
                old[r["id"]] = r
        except Exception:
            old = {}
    for r in rows:
        old[r["id"]] = r
    return [old[k] for k in sorted(old)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/A1.json")
    ap.add_argument("--store", default=DATA_ROOT)
    ap.add_argument("--cutoff", default=DEV_CUTOFF)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--min-history", type=int, default=30)
    ap.add_argument("--ids", nargs="*", default=None, help="sous-ensemble d'essais (defaut: tous)")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)
    t_start = time.time()

    by_id = {t["id"]: t for t in TRIALS_V2}
    if args.ids:
        unknown = [i for i in args.ids if i not in by_id]
        if unknown:
            raise SystemExit(f"ids inconnus: {unknown}")
        trials = [by_id[i] for i in args.ids]
    else:
        trials = list(TRIALS_V2)
    n_trials = check_preregistered(trials)
    print(f"[A1] n_trials pre-enregistres (cumule) = {n_trials} ; chaine valide ; "
          f"{len(trials)} essai(s) a evaluer")

    ds = p2.prepare_v2(args.store, cutoff=args.cutoff, top=args.top, min_history=args.min_history)
    print(f"[A1] panel <= {args.cutoff}: {ds.n_rows} lignes, {len(ds.dates)} dates, "
          f"OOS {int(ds.mask.sum())} jours, X_v2={ds.X.shape}, X_v0={ds.X_v0.shape}, "
          f"features v2={ds.X.shape[1]}")

    rows: list[dict] = []
    for t in trials:
        t0 = time.time()
        rec = p2.evaluate_trial(ds, t, n_trials=n_trials, use_cache=not args.no_cache)
        rec["n_trials_used"] = int(n_trials)
        rec["runtime_s"] = round(time.time() - t0, 1)
        rows.append(rec)
        print(f"[A1] {rec['id']} {rec['name']:32s} sharpe={rec['sharpe']:.3f} t={rec['t']:.2f} "
              f"dsr={rec['dsr']:.3f} dd={rec['max_drawdown']:.3f} x2={rec['sharpe_x2.0']:.3f} "
              f"turn={rec['turnover']:.3f} gross={rec['gross_sharpe']:.3f} "
              f"({rec['runtime_s']}s)")

    all_rows = _merge_results(rows)
    RESULTS_PATH.write_text(json.dumps(all_rows, indent=1, ensure_ascii=False), encoding="utf-8")

    evaluated = [r for r in all_rows if r.get("n_trials_used") == n_trials]
    pool = evaluated if evaluated else rows
    best = max(pool, key=lambda r: (float(r["sharpe"]), r["id"]))
    verdict, checks = p2.verdict_for(best)
    primary = next((r for r in pool if r.get("role") == "primary"), None)
    primary_verdict, primary_checks = (p2.verdict_for(primary) if primary else (None, None))

    v0 = json.loads(V0_RESULTS_PATH.read_text(encoding="utf-8")) if V0_RESULTS_PATH.exists() else []
    payload = {
        "approach": "A1", "version": "v2-deep", "verdict": verdict, "n_trials": int(n_trials),
        "sharpe_oos": round(float(best["sharpe"]), 4), "t": round(float(best["t"]), 4),
        "dsr": round(float(best["dsr"]), 4), "max_dd": round(float(best["max_drawdown"]), 4),
        "sharpe_x2": round(float(best["sharpe_x2.0"]), 4),
        "turnover": round(float(best["turnover"]), 4),
        "best_trial": best["id"], "best_config": best["name"],
        "checks": checks,
        "primary": (None if primary is None else {
            "id": primary["id"], "verdict": primary_verdict, "checks": primary_checks,
            "sharpe_oos": round(float(primary["sharpe"]), 4),
            "t": round(float(primary["t"]), 4), "dsr": round(float(primary["dsr"]), 4),
            "max_dd": round(float(primary["max_drawdown"]), 4),
            "sharpe_x2": round(float(primary["sharpe_x2.0"]), 4),
            "turnover": round(float(primary["turnover"]), 4)}),
        "dev_cutoff": args.cutoff,
        "oos_start": str(ds.dates[ds.mask][0]) if ds.mask.any() else None,
        "oos_end": str(ds.dates[ds.mask][-1]) if ds.mask.any() else None,
        "n_oos_days": int(ds.mask.sum()),
        "n_features": int(ds.X.shape[1]),
        "trials": all_rows,
        "v0_trials": v0,
        "notes": (f"Deep v2 : features enrichies + rangs cross-sectionnels, poids continus en rang, "
                  f"rebalance R, plafond, hedge beta BTC, vol targeting, nested tuning dans le train, "
                  f">=3 seeds, ablations. Champion = meilleur Sharpe net OOS parmi les essais "
                  f"pre-enregistres evalues avec n_trials={n_trials} ; DSR calcule avec n_trials cumule "
                  f"de trials.jsonl (4 v0 + {n_trials - 4} v2). Hold-out 2026-06-01->2026-12-21 non lu."),
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[A1] verdict={verdict} (best={best['id']} {best['name']}) ; "
          f"primaire={primary['id'] if primary else None}->{primary_verdict} ; "
          f"duree {time.time() - t_start:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
