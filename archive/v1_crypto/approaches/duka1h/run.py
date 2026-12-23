"""DUKA1H — run reproductible : évalue les 23 essais pré-enregistrés sur DEV seule.

Usage :
    "$PY" -m approaches.duka1h.run --out reports/DUKA1H.json
    "$PY" approaches/duka1h/run.py --out reports/DUKA1H.json

Écrit reports/DUKA1H.json (+ reports/DUKA1H.md) et n'ouvre jamais le hold-out.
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

from approaches.duka1h.src.config import (  # noqa: E402
    DEV_END, DEV_START, N_TRIALS_CHANTIER, N_TRIALS_PROJECT, N_TRIALS_TOTAL, THRESHOLDS,
)
from approaches.duka1h.src.data import load_wide  # noqa: E402
from approaches.duka1h.src.diagnostics import decomposition, gao_corr, hourly_momentum  # noqa: E402
from approaches.duka1h.src.experiments import run_all  # noqa: E402
from socle.registry.trials import count_trials, verify_chain  # noqa: E402

TRIALS_PATH = Path(__file__).resolve().parent / "trials.jsonl"
CANDIDATE = "E05"

COLS = ["sharpe", "t_stat", "dsr", "max_drawdown", "sharpe_x2", "turnover",
        "sharpe_gross", "ann_gross", "ann_cost"]


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}"


def build_report(wide, out_json: Path, out_md: Path) -> dict:
    n_ch = count_trials(TRIALS_PATH)
    if n_ch != N_TRIALS_CHANTIER or not verify_chain(TRIALS_PATH):
        raise AssertionError(f"trials.jsonl invalide : n={n_ch}")
    n_total = N_TRIALS_PROJECT + n_ch
    run = run_all(wide, n_trials=n_total)
    res = run["results"]

    cand = res[CANDIDATE]
    verdict = "GO" if cand["checks"]["pass"] else "NO-GO"
    best = max(res, key=lambda k: res[k]["sharpe"])
    best_m = res[best]

    diag = {
        "decomposition": decomposition(wide),
        "gao_corr": gao_corr(wide),
        "hourly_momentum": hourly_momentum(wide),
        "cost_proxy_bps": {s: float(v) for s, v in wide.spread_bps.dropna().items()},
        "leg_cost_bps": {s: float(v) for s, v in run["cost_bps"].dropna().items()},
        "n_symbols": len(wide.symbols),
        "n_symbols_traded": int(np.isfinite(run["cost_bps"]).sum()),
        "n_hours": int(len(wide.ts)),
        "n_days": int(len(pd.date_range(DEV_START, DEV_END, freq="D"))),
    }

    report = {
        "approach": "DUKA1H",
        "verdict": verdict,
        "candidate": CANDIDATE,
        "n_trials": int(n_ch),
        "n_trials_total": int(n_total),
        "sharpe_oos": cand["sharpe"],
        "t": cand["t_stat"],
        "dsr": cand["dsr"],
        "max_dd": cand["max_drawdown"],
        "sharpe_x2": cand["sharpe_x2"],
        "turnover": cand["turnover"],
        "dev_period": f"{DEV_START}..{DEV_END}",
        "holdout": "2021-01-01..2026-12-18 (jamais lu)",
        "notes": (
            f"DEV seule {DEV_START}..{DEV_END}, 2 192 jours calendaires, 79 instruments "
            f"présents (78 tradables), grille 1h. Candidat principal a priori {CANDIDATE} "
            f"(overnight long panier US expo 0.5, turnover 1.0/j) : Sharpe net "
            f"{cand['sharpe']:.3f}, t {cand['t_stat']:.2f}, DSR({n_total}) {cand['dsr']:.3f}, "
            f"maxDD {cand['max_drawdown']:.3f}, x2 {cand['sharpe_x2']:.3f}, turnover "
            f"{cand['turnover']:.3f}. Meilleur des 23 essais : {best} (Sharpe net "
            f"{best_m['sharpe']:.3f}). Aucun essai ne passe tous les seuils."
        ),
        "thresholds": THRESHOLDS,
        "candidate_checks": cand["checks"],
        "best_trial": best,
        "trials": res,
        "diagnostics": diag,
        "cost_model": {
            "spread_proxy": "mediane DEV (2015-2020) de spread/close*1e4 dans duka_1d",
            "leg_cost_bps": "0.5*spread_bps + 0.5 bp",
            "stress": "x2 (demi-spread et slippage doubles)",
            "turnover": "moyenne sur 2192 jours de sum_h sum_i |dw|",
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    # ----- markdown -----
    lines = []
    lines.append("# DUKA1H — Dukascopy intraday 1h (overnight / sessions / momentum) — DEV 2015-2020\n")
    lines.append(f"Verdict : **{verdict}** | n_trials = {n_total} (139 projet + {n_ch} chantier) | "
                 f"candidat a priori : {CANDIDATE} | meilleur : {best} ({best_m['sharpe']:.3f})\n")
    lines.append(f"DEV {DEV_START} → {DEV_END} seulement ; hold-out 2021-01-01 → 2026-12-18 jamais lu.\n")
    lines.append("| id | Sharpe net | t | DSR(162) | maxDD | Sharpe x2 | turnover/j | Sharpe brut | ann gross % | ann cost % |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for tid in sorted(res):
        m = res[tid]
        lines.append(
            f"| {tid} | {_fmt(m.get('sharpe'))} | {_fmt(m.get('t_stat'), 2)} | {_fmt(m.get('dsr'))} | "
            f"{_fmt(m.get('max_drawdown'))} | {_fmt(m.get('sharpe_x2'))} | {_fmt(m.get('turnover'))} | "
            f"{_fmt(m.get('sharpe_gross'))} | {_fmt(m.get('ann_gross', 0) * 100, 1)} | "
            f"{_fmt(m.get('ann_cost', 0) * 100, 2)} |"
        )
    lines.append("")
    lines.append("Seuils à passer (tous) : Sharpe ≥ 0,80 ; t ≥ 2 ; DSR(162) ≥ 0,95 ; maxDD < 0,25 ; "
                 "x2 ≥ 0,80 ; turnover ≤ 1,0/j ; ≥ 2/3 sous-périodes positives ; bat les baselines E01/E02.\n")
    lines.append("## Décomposition brute overnight / intraday (fenêtres de séance, sans coûts)\n")
    lines.append("| instrument | n | overnight %/an | Sharpe | intraday %/an | Sharpe | spread bps | coût/jambe bps | AR coût %/an |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s, d in diag["decomposition"].items():
        lines.append(f"| {s} | {d['n_sessions']} | {d['on_ann_pct']:.1f} | {d['on_sharpe']:.2f} | "
                     f"{d['intra_ann_pct']:.1f} | {d['intra_sharpe']:.2f} | {d['spread_bps']:.2f} | "
                     f"{d['leg_cost_bps']:.2f} | {d['round_trip_ann_pct']:.1f} |")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "DUKA1H.json"))
    ap.add_argument("--md", default=str(ROOT / "reports" / "DUKA1H.md"))
    args = ap.parse_args()
    wide = load_wide()
    report = build_report(wide, Path(args.out), Path(args.md))
    print(f"{'id':4s} {'sharpe':>7s} {'t':>6s} {'dsr':>6s} {'maxDD':>6s} {'x2':>6s} {'turn':>6s} {'gross':>6s}")
    for tid in sorted(report["trials"]):
        m = report["trials"][tid]
        print(f"{tid:4s} {m.get('sharpe', 0):7.3f} {m.get('t_stat', 0):6.2f} {m.get('dsr', 0):6.3f} "
              f"{m.get('max_drawdown', 0):6.3f} {m.get('sharpe_x2', 0):6.3f} "
              f"{m.get('turnover', 0):6.3f} {m.get('sharpe_gross', 0):6.3f}")
    print(f"\nVERDICT={report['verdict']} best={report['best_trial']} n_trials={report['n_trials_total']}")
    print(f"wrote {args.out} and {args.md}")


if __name__ == "__main__":
    main()
