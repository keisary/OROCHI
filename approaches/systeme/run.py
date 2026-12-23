"""OROCHI — Système composite : run reproductible.

Usage :
  "$PY" -m approaches.systeme.run --out reports/SYS.json
  "$PY" -m approaches.systeme.run --only SYS-E01,SYS-E02   (évaluation d'un sous-ensemble
                                                             déjà pré-enregistré)
Tous les essais évalués sont lus dans ``approaches/systeme/trials.jsonl`` (pré-enregistrés
AVANT le run ; chaîne SHA-256 vérifiée). DEV ≤ 2026-05-31, hold-out jamais lu.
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

from socle.registry.trials import count_trials, load_chain, verify_chain  # noqa: E402

from approaches.systeme.src.data import DEV_END, load_dev  # noqa: E402
from approaches.systeme.src.evaluate import oos_mask, evaluate_weights  # noqa: E402
from approaches.systeme.src.system import build_system_weights  # noqa: E402

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"
RESULTS_PATH = HERE / "results" / "trials_results.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "SYS.json"))
    ap.add_argument("--results", default=str(RESULTS_PATH))
    ap.add_argument("--only", default="", help="ids séparés par des virgules (défaut: tous)")
    args = ap.parse_args(argv)

    if not TRIALS_PATH.exists() or not verify_chain(TRIALS_PATH):
        raise SystemExit("trials.jsonl manquant ou chaîne invalide : pré-enregistrer avant de run")
    chain = load_chain(TRIALS_PATH)
    entries = chain.get("entries", [])
    n_trials = count_trials(TRIALS_PATH)
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    data = load_dev()
    dates = data["dates"]
    closes = data["close"]
    funding = data["funding"]
    mask = oos_mask(len(dates))

    res_path = Path(args.results)
    results: dict = {}
    if res_path.exists():
        try:
            results = json.loads(res_path.read_text(encoding="utf-8")).get("results", {})
        except Exception:
            results = {}

    cache: dict = {}
    for e in entries:
        tid = str(e["id"])
        if only and tid not in only:
            continue
        cfg = dict(e["config"])
        seed = int(cfg.get("seed", 42))
        t0 = time.time()
        w, info = build_system_weights(data, cfg, seed=seed, cache=cache)
        met = evaluate_weights(w, closes, funding, mask, n_trials=n_trials, dates=dates)
        results[tid] = {
            "id": tid, "hypothese": e["hypothese"], "config": cfg, "seed": seed,
            **met, "info": info, "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"{tid} sharpe={met['sharpe_oos']:.3f} t={met['t']:.2f} dsr={met['dsr']:.3f} "
              f"dsr_cum={met['dsr_cum']:.3f} maxdd={met['max_dd']:.3f} x2={met['sharpe_x2']:.3f} "
              f"turn={met['turnover']:.3f} sub={met['subperiod_sharpes']} "
              f"failed={met['failed_gates']} ({time.time() - t0:.0f}s)", flush=True)

    ordered = [results[str(e["id"])] for e in entries if str(e["id"]) in results]
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps({
        "n_trials": n_trials, "n_oos_periods": int(mask.sum()),
        "first_oos": str(dates[mask][0]), "last_oos": str(dates[mask][-1]),
        "results": results,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    if not ordered:
        return 0
    best = max(ordered, key=lambda r: r["sharpe_oos"])
    any_go = any(bool(r.get("go")) for r in ordered)
    verdict = "GO" if any_go else "NO-GO"
    notes = (
        f"Systeme composite (regime+MoE+overlay). Meilleur essai={best['id']} "
        f"Sharpe={best['sharpe_oos']:.3f} t={best['t']:.2f} DSR={best['dsr']:.3f} "
        f"DSR_cum(n={best['n_trials_cum']})={best['dsr_cum']:.3f} maxDD={best['max_dd']:.3f} "
        f"x2={best['sharpe_x2']:.3f} turnover={best['turnover']:.3f}. "
        f"Echecs: {', '.join(best['failed_gates']) if best['failed_gates'] else 'aucun'}. "
        f"Dev <= {DEV_END}, hold-out jamais lu."
    )
    payload = {
        "approach": "SYS",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "sharpe_oos": round(float(best["sharpe_oos"]), 4),
        "t": round(float(best["t"]), 4),
        "dsr": round(float(best["dsr"]), 4),
        "dsr_cum": round(float(best["dsr_cum"]), 4),
        "max_dd": round(float(best["max_dd"]), 4),
        "sharpe_x2": round(float(best["sharpe_x2"]), 4),
        "turnover": round(float(best["turnover"]), 4),
        "best_trial": best["id"],
        "go_trials": [r["id"] for r in ordered if r.get("go")],
        "n_oos_periods": int(mask.sum()),
        "n_dates": int(len(dates)),
        "dev_end": DEV_END,
        "trials": [
            {k: r[k] for k in (
                "id", "sharpe_oos", "t", "dsr", "dsr_cum", "n_trials_cum", "max_dd", "sharpe_x2",
                "turnover", "total_return", "subperiod_sharpes", "n_subperiods_positive",
                "sharpe_gross", "gates", "go", "failed_gates", "seed", "elapsed_s")}
            for r in ordered
        ],
        "notes": notes,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"verdict={verdict} n_trials={n_trials} best={best['id']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
