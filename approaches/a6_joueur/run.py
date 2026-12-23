#!/usr/bin/env python
"""A6 — Le Joueur : PPO walk-forward (pre-enregistrement + evaluation OOS dev).

Usage :
    PY313="C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe"
    "$PY313" -m approaches.a6_joueur.run --out reports/A6.json
    "$PY313" -m approaches.a6_joueur.run --folds 0,1 --seeds 0          # smoke

Protocole : COMMON.md (univers top-50 volume, couts 5+1 bps, funding, walk-forward
purge 365/90/7, DEV <= 2026-05-31, hold-out JAMAIS lu). n_trials = count_trials.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from approaches.a6_joueur.src import data as D  # noqa: E402
from approaches.a6_joueur.src.walkforward import (  # noqa: E402
    evaluate_oos, frames_from_weights, run_walkforward, verdict_from_metrics,
)
from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402

APPROACH = "A6"
TRIALS_PATH = ROOT / "approaches/a6_joueur/trials.jsonl"
RESULTS_PATH = ROOT / "approaches/a6_joueur/results/a6_results.json"

TRIAL_SPECS = [
    {
        "id": "A6-E01",
        "hypothese": ("Un agent PPO (acteur-critique par actif, 3 seeds ensemblistes par fold) "
                      "apprenant des poids market-neutral sur le top-50 perps avec recompense nette "
                      "(couts 6 bps + funding, aversion au risque 1) bat tsmom_30 (0.741) et tous "
                      "les seuils COMMON en OOS."),
        "features": ("9 features cross-section z-scorees par date : ret1, ret3, ret7, ret30, vol7, "
                     "vol30 (log), funding_z, taker_z (taker_buy_base/volume), qv_z (log quote volume)"),
        "modele": ("PPO maison : encodeur MLP par actif (hidden 24, tanh), tete acteur -> tanh -> "
                   "poids |w|1 dollar-neutres (alpha persistance init 2.0), critique pooling "
                   "(moyenne, ecart-type), sigma appris ; 40 iterations, lr 3e-3, clip 0.2, "
                   "gamma 0.99, GAE 0.95, 4 epochs PPO, reward scale 100, risk aversion 1.0"),
        "metrique": "sharpe net OOS (walk-forward purge 365/90/7, 24 folds, 3 seeds/fold)",
        "seuil": ("Sharpe OOS >= 0.8 ; t >= 2 ; DSR >= 0.95 ; maxDD < 0.25 ; Sharpe x2 >= 0.8 ; "
                  "bat tsmom_30 (0.741) et random (-0.239)"),
        "split": "DEV <= 2026-05-31 ; hold-out 2026-06-01..2026-12-21 interdit",
        "ppo_kwargs": {},
    },
    {
        "id": "A6-E02",
        "hypothese": ("Variante de reglage dev : persistance reduite (init_alpha 0.5), lr 0.01, "
                      "sigma annealed vers log_std_end=-2.3 -> moins de turnover, meilleur Sharpe net."),
        "features": "identiques a A6-E01",
        "modele": "identiques a A6-E01 sauf init_alpha=0.5, lr=0.01, log_std_end=-2.3",
        "metrique": "sharpe net OOS (walk-forward purge 365/90/7, 24 folds, 3 seeds/fold)",
        "seuil": "identiques a A6-E01",
        "split": "DEV <= 2026-05-31 ; hold-out 2026-06-01..2026-12-21 interdit",
        "ppo_kwargs": {"init_alpha": 0.5, "lr": 0.01, "log_std_end": -2.3},
    },
]


def ensure_preregistered() -> None:
    chain = load_chain(TRIALS_PATH)
    have = {e.get("id") for e in chain.get("entries", [])}
    for spec in TRIAL_SPECS:
        if spec["id"] in have:
            continue
        e = {k: v for k, v in spec.items() if k != "ppo_kwargs"}
        e["date_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        preregister(TRIALS_PATH, e)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/A6.json")
    ap.add_argument("--folds", default=None, help="indices de folds separes par des virgules (smoke)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--trials", default="A6-E01,A6-E02")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-preregister", action="store_true")
    args = ap.parse_args(argv)

    if not args.no_preregister:
        ensure_preregistered()
    n_trials = count_trials(TRIALS_PATH)
    chain_ok = verify_chain(TRIALS_PATH)

    panel = D.load_panel()
    ds = D.build_dataset(panel)
    print(f"[A6] panel {panel.shape} ; dataset T={len(ds.dates)} N={len(ds.symbols)} "
          f"F={ds.features.shape[2]} ; device={args.device} ; n_trials={n_trials}")

    seeds = tuple(int(s) for s in args.seeds.split(","))
    folds = [int(f) for f in args.folds.split(",")] if args.folds else None
    wanted = set(args.trials.split(","))

    results = []
    for spec in TRIAL_SPECS:
        if spec["id"] not in wanted:
            continue
        t0 = time.time()
        kwargs = dict(spec["ppo_kwargs"])
        weights, covered, diag = run_walkforward(ds, seeds=seeds, device=args.device,
                                                 ppo_kwargs=kwargs, folds=folds, verbose=True)
        ev = evaluate_oos(ds, weights, covered, n_trials=n_trials)
        summary = ev["summary"]
        verdict, checks = verdict_from_metrics(summary, n_trials)
        elapsed = round(time.time() - t0, 1)
        rec = {"id": spec["id"], "verdict": verdict, "checks": checks, **summary,
               "elapsed_s": elapsed, "n_folds": len(diag)}
        results.append(rec)
        print(f"[A6] {spec['id']}: verdict={verdict} sharpe={summary['sharpe_oos']:.4f} "
              f"t={summary['t']:.2f} dsr={summary['dsr']:.4f} dd={summary['max_dd']:.4f} "
              f"x2={summary['sharpe_x2']:.4f} turn={summary['turnover']:.4f} ({elapsed}s)")

    if not results:
        raise SystemExit("aucun essai selectionne")

    best = max(results, key=lambda r: float(r["sharpe_oos"]))
    overall = "GO" if any(r["verdict"] == "GO" for r in results) else "NO-GO"
    payload = {
        "approach": APPROACH,
        "verdict": overall,
        "n_trials": int(n_trials),
        "chain_ok": bool(chain_ok),
        "sharpe_oos": best["sharpe_oos"],
        "t": best["t"],
        "dsr": best["dsr"],
        "max_dd": best["max_dd"],
        "sharpe_x2": best["sharpe_x2"],
        "turnover": best["turnover"],
        "best_trial": best["id"],
        "trials": results,
        "notes": ("PPO walk-forward 24 folds x 3 seeds (ensemble moyenne des poids deterministes). "
                  "DEV <= 2026-05-31 ; hold-out non lu."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"trials": results}, indent=1), encoding="utf-8")
    print(f"[A6] -> {out} | verdict={overall} best={best['id']} n_trials={n_trials}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
