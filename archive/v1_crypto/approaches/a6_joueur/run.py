#!/usr/bin/env python
"""A6 — Le Joueur v2 (deep-dive PPO) : pre-enregistrement + run OOS final reproductible.

Usage :
    PY313="C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe"
    "$PY313" -m approaches.a6_joueur.run --out reports/A6.json
    "$PY313" -m approaches.a6_joueur.run --folds 0,1 --seeds 0 --out /tmp/smoke.json  # smoke

Protocole : COMMON.md / OBJECTIVE.md (univers top-50 volume, couts 5+1 bps, funding,
walk-forward purge 365/90/7, DEV <= 2026-05-31, hold-out JAMAIS lu).
La configuration finale (A6-E03) a ete selectionnee par validation interne uniquement
(`tune_inner.py`, 270 j train / 7 j embargo / 87 j val dans chaque fenetre train).
Tout chiffre OOS ci-dessous est produit par UN essai pre-enregistre (A6-E03) ; n_trials
= count_trials(trials.jsonl) (E01/E02 v0 + E03).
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

from approaches.a6_joueur.src import data as D  # noqa: E402
from approaches.a6_joueur.src.pipeline import (  # noqa: E402
    evaluate_oos_v2, run_walkforward_v2, verdict_checks,
)
from socle.backtest.metrics import deflated_sharpe_ratio  # noqa: E402
from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402

APPROACH = "A6"
TRIALS_PATH = ROOT / "approaches/a6_joueur/trials.jsonl"
RESULTS_PATH = ROOT / "approaches/a6_joueur/results/a6_results_v2.json"
WEIGHTS_PATH = ROOT / "approaches/a6_joueur/results/final_weights.npz"

MOM = D.MOM_IDX_V2

# --- configuration finale v2 (selectionnee en validation interne, cf. tune_inner_v2.json) ---
FINAL_TRIAL = {
    "id": "A6-E03",
    "hypothese": (
        "PPO profond v2 (21 features causales dont momentum composite, lissage d'execution "
        "kappa, prior momentum, 5 seeds ensemblistes par fold) + vol targeting causal 10 % "
        "apprend une politique cross-sectionnelle market-neutral robuste multi-regime : "
        "Sharpe net OOS >= 0.8, t >= 2, DSR >= 0.95, maxDD < 0.25, Sharpe x2 >= 0.8, "
        "turnover <= 1, positif dans >= 2/3 sous-periodes."
    ),
    "features": (
        "21 features cross-section z-scorees par date (bornes +-5, 0 hors univers) : "
        "ret1, ret3, ret7, ret14, ret30, ret60, ret90, mom (ret30+ret60+ret90), vol7, vol30, "
        "volratio, range, taker (taker_buy_base/volume), log_trades, log_qv, qv_rel30, "
        "funding, fund_mean7, fund_mean30, age, beta_btc (30 j)"
    ),
    "modele": (
        "PPO maison : encodeur MLP par actif (21 -> 24, tanh), tete acteur (init std 0.05) "
        "-> tanh -> poids |w|1=1 dollar-neutres + alpha*w_prev (init 2.0), prior fixe sur la "
        "feature mom (coefficient 0.5), critique pooling (moyenne, ecart-type), sigma appris ; "
        "60 iterations, lr 3e-3, clip 0.2, gamma 0.99, GAE 0.95, 4 epochs PPO, reward scale 100, "
        "risk_aversion 1.0 (var_scale 1.0) ; execution lissage kappa=0.2 ; "
        "5 seeds par fold, poids = moyenne des politiques deterministes renormalisee |w|1=1 ; "
        "overlay vol targeting causal cible 10 % annualise (30 j, levier [0.2, 2.0], warmup 60 j)"
    ),
    "metrique": "sharpe net OOS (walk-forward purge 365/90/7, 24 folds, 5 seeds/fold) + tous seuils OBJECTIVE",
    "seuil": (
        "Sharpe OOS >= 0.8 ; t >= 2 ; DSR >= 0.95 (n_trials total) ; maxDD < 0.25 ; "
        "Sharpe x2 >= 0.8 ; turnover <= 1.0 ; >= 2/3 sous-periodes positives ; "
        "bat tsmom_30 (0.741) et random_5_5 (-0.239)"
    ),
    "split": "DEV <= 2026-05-31 ; hold-out 2026-06-01..2026-12-21 interdit",
    "selection": (
        "nested inner uniquement : argmax val_sharpe_pooled sur 27 configs / 12 folds x 2 seeds "
        "(270/7/87 dans le train) -> v2_sm0.2_pr0.5_vt10_it60 (0.580 ; 2e 0.565) ; "
        "results/selection_inner.json ; aucun OOS utilise"
    ),
    "ppo_kwargs": {"smooth": 0.2, "prior_scale": 0.5, "prior_idx": MOM, "iterations": 60},
    "overlay": {"vt_target": 0.10, "vt_lookback": 30, "vt_cap": 2.0, "vt_floor": 0.2},
}

# n_trials cumule du projet OROCHI au moment d'A6-E03 : 115 essais existants
# (47 v0 + 36 SYS + 5 A1 deep + 26 A2 deep + 1 A2-HOLDOUT ; registry main 51791de)
# + A6-E03 = 116. Sert au DSR cumule exige par OBJECTIVE.md.
N_TRIALS_CUM = 116


def ensure_preregistered(spec: dict) -> bool:
    chain = load_chain(TRIALS_PATH)
    have = {e.get("id") for e in chain.get("entries", [])}
    if spec["id"] in have:
        return False
    e = {k: v for k, v in spec.items() if k not in ("ppo_kwargs", "overlay")}
    e["params"] = {"ppo_kwargs": spec.get("ppo_kwargs", {}), "overlay": spec.get("overlay")}
    e["date_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    preregister(TRIALS_PATH, e)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/A6.json"))
    ap.add_argument("--folds", default=None)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-preregister", action="store_true")
    args = ap.parse_args(argv)

    if not args.no_preregister:
        added = ensure_preregistered(FINAL_TRIAL)
        print(f"[A6] preregistration {'ajoutee' if added else 'deja presente'} : {FINAL_TRIAL['id']}")
    n_trials = count_trials(TRIALS_PATH)
    chain_ok = verify_chain(TRIALS_PATH)
    print(f"[A6] n_trials={n_trials} chain_ok={chain_ok}")

    panel = D.load_panel()
    ds = D.build_dataset(panel, feature_set="v2")
    print(f"[A6] panel {panel.shape} ; dataset T={len(ds.dates)} N={len(ds.symbols)} F={ds.features.shape[2]}")

    seeds = tuple(int(s) for s in args.seeds.split(","))
    folds = [int(f) for f in args.folds.split(",")] if args.folds else None
    t0 = time.time()
    weights, covered, seed_weights, raw_weights, diag = run_walkforward_v2(
        ds, ppo_kwargs=dict(FINAL_TRIAL["ppo_kwargs"]), seeds=seeds, folds=folds,
        workers=args.workers, overlay=FINAL_TRIAL.get("overlay"), feature_set="v2", verbose=True,
    )
    elapsed = round(time.time() - t0, 1)
    ev = evaluate_oos_v2(ds, weights, covered, n_trials=n_trials,
                         seed_weights=seed_weights, raw_weights=raw_weights)
    summary = ev["summary"]
    summary["dsr_cum"] = float(deflated_sharpe_ratio(ev["returns"], n_trials=N_TRIALS_CUM))
    summary["n_trials_cum"] = int(N_TRIALS_CUM)
    verdict, checks = verdict_checks(summary)
    if summary["dsr_cum"] < 0.95:
        checks["dsr_cum>=0.95"] = False
        verdict = "NO-GO"
    else:
        checks["dsr_cum>=0.95"] = True
    rec = {"id": FINAL_TRIAL["id"], "verdict": verdict, "checks": checks, **summary,
           "elapsed_s": elapsed, "n_folds": len(diag), "seeds": list(seeds),
           "ppo_kwargs": FINAL_TRIAL["ppo_kwargs"], "overlay": FINAL_TRIAL.get("overlay")}
    print(f"[A6] {FINAL_TRIAL['id']}: verdict={verdict} sharpe={summary['sharpe_oos']:.4f} "
          f"t={summary['t']:.2f} dsr={summary['dsr']:.4f} dsr_cum{summary['n_trials_cum']}={summary['dsr_cum']:.4f} "
          f"dd={summary['max_dd']:.4f} x2={summary['sharpe_x2']:.4f} turn={summary['turnover']:.4f} ({elapsed}s)")

    payload = {
        "approach": APPROACH,
        "version": "v2-deep",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "n_trials_scope": "approaches/a6_joueur/trials.jsonl (A6-E01, E02 v0 + A6-E03 v2)",
        "n_trials_cum": int(N_TRIALS_CUM),
        "chain_ok": bool(chain_ok),
        "sharpe_oos": summary["sharpe_oos"],
        "t": summary["t"],
        "dsr": summary["dsr"],
        "dsr_cum": summary["dsr_cum"],
        "max_dd": summary["max_dd"],
        "sharpe_x2": summary["sharpe_x2"],
        "turnover": summary["turnover"],
        "total_return": summary["total_return"],
        "dates": summary["dates"],
        "n_periods": summary["n_periods"],
        "subperiods": summary["subperiods"],
        "seed_dispersion_summary": summary.get("seed_dispersion_summary"),
        "decomposition_bps_day": summary.get("decomposition_bps_day"),
        "raw_no_overlay": summary.get("raw_no_overlay"),
        "best_trial": FINAL_TRIAL["id"],
        "trials": [rec],
        "checks": checks,
        "notes": (
            "PPO v2 (21 features, prior momentum 0.5, lissage execution 0.2, 5 seeds/fold, "
            "vol targeting causal 10 %). Configuration choisie par validation interne nested "
            "(tune_inner.py, 15 configs, aucun OOS) ; A6-E03 = unique essai OOS v2. "
            "DEV <= 2026-05-31 ; hold-out non lu."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({"trial": rec, "diag": diag}, indent=1, default=str), encoding="utf-8")
    if folds is None:
        np.savez_compressed(WEIGHTS_PATH, weights=weights.astype(np.float32),
                            seed_weights=seed_weights.astype(np.float32),
                            raw_weights=raw_weights.astype(np.float32),
                            covered=covered,
                            dates=np.array([str(d.date()) for d in ds.dates]),
                            symbols=np.array(ds.symbols))
    print(f"[A6] -> {out} | verdict={verdict} | n_trials={n_trials} | chain_ok={chain_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
