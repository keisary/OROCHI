#!/usr/bin/env python
"""A7 — Le Réseau : GNN cross-asset (graphe de corrélations dynamique).

Usage :
    PY313 approaches/a7_reseau/run.py --out reports/A7.json
    PY313 -m approaches.a7_reseau.run --out reports/A7.json

Prérequis : les essais du slate DEFAULT_TRIALS sont pré-enregistrés dans
approaches/a7_reseau/trials.jsonl (socle.registry.trials.preregister).
Le panel est tronqué à ts <= 2026-05-31 (UTC) : le hold-out final n'est pas lu.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.registry.trials import count_trials, load_chain  # noqa: E402

from approaches.a7_reseau.src.panel import (  # noqa: E402
    DATA_ROOT, PROTO, build_dataset, load_panel, oos_mask,
)
from approaches.a7_reseau.src.pipeline import (  # noqa: E402
    DEFAULT_TRIALS, compute_verdict, evaluate_trial, reference_tsmom_30,
)

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"


def _pick_device(name: str) -> str:
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return name


def _trial_summary(res: dict) -> dict:
    m1 = res["metrics_x1"]
    m2 = res["metrics_x2"]
    cfg = res["cfg"]
    return {
        "id": res["id"],
        "role": res.get("role", ""),
        "kind": cfg["kind"],
        "k": int(cfg.get("k", 0)),
        "hidden": int(cfg.get("hidden", 0)),
        "layers": int(cfg.get("layers", 0)),
        "portfolio": cfg.get("portfolio", "continuous"),
        "epochs": int(cfg.get("epochs", 0)),
        "sharpe_oos": round(float(m1["sharpe"]), 6),
        "t": round(float(m1["t_stat"]), 4),
        "dsr": round(float(m1["dsr"]), 6),
        "max_dd": round(float(m1["max_drawdown"]), 6),
        "total_return": round(float(m1["total_return"]), 6),
        "sharpe_x1_5": round(float(res["metrics_x1.5"]["sharpe"]), 6),
        "sharpe_x2": round(float(m2["sharpe"]), 6),
        "turnover": round(float(m1.get("turnover", 0.0)), 6),
        "n_periods": int(m1["n_periods"]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A7 Le Réseau — GNN cross-asset")
    ap.add_argument("--store", default=DATA_ROOT)
    ap.add_argument("--out", default="reports/A7.json")
    ap.add_argument("--trials", default=str(TRIALS_PATH))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args(argv)

    t0 = time.time()
    trials_path = Path(args.trials)
    if not trials_path.is_absolute():
        trials_path = ROOT / trials_path
    n_trials = count_trials(trials_path)
    chain_ids = {e.get("id") for e in load_chain(trials_path).get("entries", [])}
    missing = [c["id"] for c in DEFAULT_TRIALS if c["id"] not in chain_ids]
    if missing:
        raise SystemExit(
            f"Essais non pré-enregistrés dans {trials_path}: {missing}. "
            "Pré-enregistrer via socle.registry.trials.preregister avant d'évaluer.")
    device = _pick_device(args.device)

    bars, dates = load_panel(args.store)
    data = build_dataset(bars, dates)
    T = len(dates)
    mask = oos_mask(T)
    idx_oos = [i for i, v in enumerate(mask) if v]

    results = {}
    for cfg in DEFAULT_TRIALS:
        res = evaluate_trial(cfg, data, n_trials=n_trials, device=device)
        results[cfg["id"]] = res
        s = _trial_summary(res)
        print(f"[{s['id']}] {s['kind']} k={s['k']} {s['portfolio']:10s} "
              f"sharpe={s['sharpe_oos']:.3f} t={s['t']:.2f} dsr={s['dsr']:.3f} "
              f"maxdd={s['max_dd']:.3f} x2={s['sharpe_x2']:.3f} "
              f"turn={s['turnover']:.3f}", flush=True)

    primary = results["A7-E01"]
    mlp = results["A7-E02"]
    ok, checks = compute_verdict(primary, mlp)
    verdict = "GO" if ok else "NO-GO"
    m1 = primary["metrics_x1"]
    m2 = primary["metrics_x2"]
    ref = reference_tsmom_30(data, n_trials=n_trials)

    out = {
        "approach": "A7",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "sharpe_oos": round(float(m1["sharpe"]), 6),
        "t": round(float(m1["t_stat"]), 4),
        "dsr": round(float(m1["dsr"]), 6),
        "max_dd": round(float(m1["max_drawdown"]), 6),
        "sharpe_x2": round(float(m2["sharpe"]), 6),
        "turnover": round(float(m1.get("turnover", 0.0)), 6),
        "notes": (
            f"Primary {primary['id']}: GCN k=5, 2x32, cible fwd_ret_7 z, poids continus "
            f"dollar-neutres |w|=1. Contrôle MLP apparié {mlp['id']}: sharpe "
            f"{mlp['metrics_x1']['sharpe']:.3f} vs GCN {m1['sharpe']:.3f}. "
            f"Hold-out >=2026-06-01 exclu ; OOS = fenêtres test walk-forward sur "
            f"dates <= 2026-05-31."
        ),
        "protocol": {
            **PROTO,
            "target_horizon": 7,
            "costs": "taker 5 bps + slippage 1 bp sur turnover ; funding journalier",
            "universe": "top-50 volume quote median 30j, historique >= 30j, |w|=1",
            "holdout": "exclu : panel tronque a ts <= 2026-05-31 UTC",
            "device": device,
        },
        "dates": {
            "n_dates": int(T),
            "first": str(dates[0].date()),
            "last": str(dates[-1].date()),
            "n_oos_days": int(mask.sum()),
            "oos_first": str(dates[idx_oos[0]].date()),
            "oos_last": str(dates[idx_oos[-1]].date()),
        },
        "primary": "A7-E01",
        "checks": {k: bool(v) for k, v in checks.items()},
        "gcn_beats_mlp": bool(m1["sharpe"] > mlp["metrics_x1"]["sharpe"]),
        "mlp_control": _trial_summary(mlp),
        "reference_tsmom_30_same_window": {
            "sharpe": round(float(ref["sharpe"]), 6),
            "t": round(float(ref["t_stat"]), 4),
            "dsr": round(float(ref["dsr"]), 6),
            "max_dd": round(float(ref["max_drawdown"]), 6),
            "turnover": round(float(ref.get("turnover", 0.0)), 6),
            "note": "regle S0 tsmom_30 re-evaluee sur le meme OOS tronque (reference, non comptee dans n_trials)",
        },
        "trials": [_trial_summary(results[c["id"]]) for c in DEFAULT_TRIALS],
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"verdict={verdict} n_trials={n_trials} -> {out_path} ({out['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
