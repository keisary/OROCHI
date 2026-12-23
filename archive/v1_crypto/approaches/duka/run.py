#!/usr/bin/env python
"""DUKA — run reproductible des essais pré-enregistrés (DEV 2003-05-04 -> 2018-12-31).

Usage (depuis la racine du worktree) :
    "$PY" -m approaches.duka.run --out reports/DUKA.json
    "$PY" approaches/duka/run.py --out reports/DUKA.json

Lit approaches/duka/trials.jsonl (chaîne vérifiée), construit signaux/poids, évalue
chaque essai sur DEV uniquement, et écrit reports/DUKA.json. Aucun paramètre n'est
choisi ici : tout est dans le pré-enregistrement.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.duka.src.data import DEFAULT_STORE, load_bundle  # noqa: E402
from approaches.duka.src.evaluate import decompose, yearly_metrics  # noqa: E402
from approaches.duka.src.experiments import Builder, evaluate_entry  # noqa: E402
from socle.backtest.metrics import pbo_cscv, sharpe  # noqa: E402
from socle.registry.trials import count_trials, load_chain, verify_chain  # noqa: E402

DEFAULT_TRIALS = ROOT / "approaches" / "duka" / "trials.jsonl"
REGISTRY_SUMMARY = ROOT / "registry" / "trials_summary.json"
PRIMARY_ID = "DUKA-E03"
VARIANT_IDS = ("DUKA-E04", "DUKA-E05", "DUKA-E06", "DUKA-E07", "DUKA-E08")
EXTRA_VARIANT_IDS = ("DUKA-E19", "DUKA-E20", "DUKA-E21", "DUKA-E22", "DUKA-E23")
BASELINE_IDS = ("DUKA-E01", "DUKA-E02")


def project_trials() -> int:
    if REGISTRY_SUMMARY.exists():
        return int(json.loads(REGISTRY_SUMMARY.read_text(encoding="utf-8"))["total_n_trials"])
    return 115


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not np.isfinite(v) else v
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def run(store_root: str = DEFAULT_STORE, trials_path: Path = DEFAULT_TRIALS,
        out_path: Path | None = None, verbose: bool = True) -> dict:
    if not verify_chain(trials_path):
        raise SystemExit(f"chaîne d'essais invalide : {trials_path}")
    entries = load_chain(trials_path).get("entries", [])
    n_duka = count_trials(trials_path)
    n_total = project_trials() + n_duka
    if not entries:
        raise SystemExit("aucun essai pré-enregistré")

    bundle = load_bundle(store_root)
    builder = Builder(bundle)
    main_params = next(e["params"] for e in entries if e["id"] == PRIMARY_ID)
    builder.main_params = main_params

    results: dict[str, dict] = {}
    rows: list[dict] = []
    for e in entries:
        res = evaluate_entry(builder, e, n_trials=n_total)
        results[e["id"]] = res
        m = res["metrics"]
        sub = res["subperiods"]
        n_pos = sum(1 for v in sub.values() if v["positive"])
        row = {
            "id": e["id"], "role": e.get("role", ""), "famille": e.get("famille", ""),
            "sharpe": m["sharpe"], "t_stat": m["t_stat"], "dsr": m["dsr"],
            "max_drawdown": m["max_drawdown"], "turnover": m["turnover"],
            "sharpe_x2": m["sharpe_x2"], "t_x2": m["t_x2"],
            "total_return": m["total_return"], "n_periods": m["n_periods"],
            "vol_ann": m.get("vol_ann"), "ann_return": m.get("ann_return"),
            "sharpe_gross": m.get("sharpe_gross"), "ann_cost": m.get("ann_cost"),
            "avg_gross": (res.get("diag") or {}).get("avg_gross"),
            "subperiods_positive": n_pos, "pass": res["checks"]["pass"],
            "checks": res["checks"]["checks"],
            "subperiods": sub,
        }
        rows.append(row)
        if verbose:
            print(f"{row['id']:9s} {row['famille']:24s} Sh {row['sharpe']:6.3f} t {row['t_stat']:5.2f} "
                  f"DSR {row['dsr']:5.3f} DD {row['max_drawdown']:5.3f} x2 {row['sharpe_x2']:6.3f} "
                  f"turn {row['turnover']:5.3f} sub {n_pos}/3 pass={row['pass']}")

    primary = results[PRIMARY_ID]
    pm = primary["metrics"]
    p_sub = primary["subperiods"]
    n_pos_primary = sum(1 for v in p_sub.values() if v["positive"])
    base = {bid: results[bid]["metrics"] for bid in BASELINE_IDS}
    beats = bool(pm["sharpe"] > base["DUKA-E01"]["sharpe"] and pm["sharpe"] > base["DUKA-E02"]["sharpe"])
    variant_metrics = {vid: results[vid]["metrics"]["sharpe"] for vid in VARIANT_IDS}
    variant_min, variant_max = min(variant_metrics.values()), max(variant_metrics.values())
    criteria = {
        "all_thresholds": bool(primary["checks"]["pass"]),
        "subperiods_positive_ge_2of3": bool(n_pos_primary >= 2),
        "beats_baselines": beats,
        "variants_ge_3": bool(len(VARIANT_IDS) >= 3),
        "single_non_nested_spec": True,
    }
    verdict = "GO" if all(criteria.values()) else "NO-GO"

    # diagnostics du candidat principal
    diag_primary = decompose(primary["returns"], primary["gross"], primary["fees"],
                             primary["weights"], mask=primary["mask"])
    diag_primary["yearly"] = yearly_metrics(primary["returns"])
    diag_primary["diag"] = primary.get("diag")
    diag_primary["subperiods"] = p_sub

    # PBO sur les essais non-nested (retours complets, hors nested)
    non_nested = [r["id"] for r in rows if r["id"] != "DUKA-E18"]
    mat = pd.DataFrame({i: results[i]["returns"].reindex(bundle.dates).fillna(0.0) for i in non_nested})
    try:
        pbo = float(pbo_cscv(mat.to_numpy(), n_splits=10))
    except Exception:  # noqa: BLE001
        pbo = float("nan")

    # dispersion des variantes (min/max)
    out = {
        "approach": "DUKA",
        "verdict": verdict,
        "n_trials": int(n_total),
        "n_trials_duka": int(n_duka),
        "n_trials_project_before": int(project_trials()),
        "sharpe_oos": float(pm["sharpe"]),
        "t": float(pm["t_stat"]),
        "dsr": float(pm["dsr"]),
        "max_dd": float(pm["max_drawdown"]),
        "sharpe_x2": float(pm["sharpe_x2"]),
        "turnover": float(pm["turnover"]),
        "primary_id": PRIMARY_ID,
        "primary_role": primary["role"],
        "criteria": criteria,
        "notes": (
            f"DEV 2003-05-04..2018-12-31 uniquement (hold-out 2019+ jamais lu) ; candidat principal "
            f"{PRIMARY_ID} (a priori) : verdict {verdict} ; n_trials = {project_trials()} cumul projet "
            f"+ {n_duka} DUKA = {n_total} ; variantes {VARIANT_IDS} Sharpe min/max = "
            f"{variant_min:.3f}/{variant_max:.3f} ; PBO={pbo:.3f}."
        ),
        "protocol": {
            "dev_start": "2003-05-04", "dev_end": "2018-12-31",
            "holdout_excluded": "2019-01-01 -> 2026-12-19",
            "universe": "écran DEV : n_valid>=500, invalid_frac<=1%, spread médian<=10bps, vol 4-40% "
                        "-> 48 instruments ; filtre causal quotidien (barre valide, >=253 barres, "
                        "spread médian glissant 252j <=10bps)",
            "n_symbols_static": int(bundle.static_keep.sum()),
            "n_symbols_total_panel": len(bundle.symbols),
            "avg_active_mean": float(bundle.eligible.sum(axis=1).mean()),
            "cost": "sum |dW| * (0.5*spread_bps_t + 0.5bp) / 1e4 ; stress x2 ; pas de funding",
            "metrics": "sharpe x sqrt(252), DSR Bailey-Lopez de Prado, maxDD, turnover",
            "dsr_n_trials": int(n_total),
        },
        "universe_symbols": sorted(bundle.static_keep[bundle.static_keep].index.tolist()),
        "baselines": {k: {"sharpe": v["sharpe"], "t_stat": v["t_stat"], "dsr": v["dsr"],
                          "max_drawdown": v["max_drawdown"], "turnover": v["turnover"],
                          "sharpe_x2": v["sharpe_x2"], "total_return": v["total_return"]}
                      for k, v in base.items()},
        "variants": {vid: {k: results[vid]["metrics"][k] for k in
                           ("sharpe", "t_stat", "dsr", "max_drawdown", "turnover", "sharpe_x2")}
                     for vid in VARIANT_IDS},
        "extra_variants": {vid: {k: results[vid]["metrics"][k] for k in
                                 ("sharpe", "t_stat", "dsr", "max_drawdown", "turnover", "sharpe_x2",
                                  "sharpe_gross", "ann_cost")}
                           for vid in EXTRA_VARIANT_IDS if vid in results},
        "variants_dispersion": {"min_sharpe": variant_min, "max_sharpe": variant_max,
                                "range": variant_max - variant_min},
        "primary_diagnostics": diag_primary,
        "pbo": pbo,
        "trials": rows,
        "nested_journal": results["DUKA-E18"].get("journal"),
        "dates": {"first": str(bundle.dates[0]), "last": str(bundle.dates[-1]),
                  "n_dates": int(len(bundle.dates))},
    }
    out = _clean(out)
    if out_path is not None:
        out_path = Path(out_path)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DUKA — trend multi-actifs (DEV <= 2018-12-31)")
    ap.add_argument("--store", default=DEFAULT_STORE)
    ap.add_argument("--trials", default=str(DEFAULT_TRIALS))
    ap.add_argument("--out", default="reports/DUKA.json")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    out = run(args.store, Path(args.trials), Path(args.out), verbose=not args.quiet)
    print(f"DUKA — {out['verdict']} | primary {out['primary_id']} | Sharpe {out['sharpe_oos']:.3f} "
          f"t {out['t']:.2f} DSR {out['dsr']:.3f} DD {out['max_dd']:.3f} x2 {out['sharpe_x2']:.3f} "
          f"turn {out['turnover']:.3f} | n_trials={out['n_trials']} | PBO={out['pbo']:.3f}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
