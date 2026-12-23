#!/usr/bin/env python
"""Ouverture UNIQUE du hold-out pour A2-E38 (protocole docs/HOLDOUT-A2.md).

Usage: PY="...python-3.14.9..."; "$PY" tools/run_holdout_a2.py
Ecrit reports/A2-HOLDOUT.json et ajoute l'entree A2-HOLDOUT a trials.jsonl (avant eval).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a2_porteur.src.data import DEFAULT_STORE, eligibility, load_panel, pivot  # noqa: E402
from approaches.a2_porteur.src.evaluate import evaluate_variant  # noqa: E402
from approaches.a2_porteur.src.pipeline import build_weights  # noqa: E402
from socle.baselines.rules import tsmom  # noqa: E402
from socle.registry.trials import (count_trials, load_chain, preregister,  # noqa: E402
                                   verify_chain)

HOLDOUT_START = pd.Timestamp("2026-06-01", tz="UTC")
HOLDOUT_LAST_EVAL = pd.Timestamp("2026-12-20", tz="UTC")
DATA_END = pd.Timestamp("2026-12-21", tz="UTC")
TRIALS_PATH = ROOT / "approaches" / "a2_porteur" / "trials.jsonl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "A2-HOLDOUT.json"))
    args = ap.parse_args(argv)

    chain = load_chain(TRIALS_PATH)
    have = {e.get("id") for e in chain.get("entries", [])}
    if "A2-HOLDOUT" not in have:
        preregister(TRIALS_PATH, {
            "id": "A2-HOLDOUT",
            "hypothese": ("Le candidat A2-E38 (params figes) confirme sur le hold-out "
                          "2026-06-01 -> 2026-12-20 : Sharpe net > 0 et rendement total > 0."),
            "modele": "A2-E38 (carry funding, fenetre 7j, lag 0, quintiles 30%, age>=90, invvol, rebal 1, f_{t+1})",
            "metrique": "sharpe net hold-out ; rendement total ; maxDD",
            "seuil": "> 0 (confirmation forte si >= 0.8)",
            "split": "hold-out 2026-06-01 -> 2026-12-21, ouvert une seule fois",
            "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    if not verify_chain(TRIALS_PATH):
        raise SystemExit("chaine trials.jsonl invalide")
    entries = load_chain(TRIALS_PATH)["entries"]

    panel = load_panel(DEFAULT_STORE)
    panel = panel[panel["ts"] <= DATA_END].reset_index(drop=True)
    dates = pd.to_datetime(sorted(panel["ts"].unique()), utc=True)
    closes = pivot(panel, "close")
    funding = pivot(panel, "funding")
    elig = eligibility(panel).reindex(index=closes.index, columns=closes.columns).fillna(False)

    e38 = [e for e in entries if e.get("id") == "A2-E38"][0]
    params = dict(e38["params"])
    w, billed = build_weights(params, funding, closes, elig)

    mask = np.asarray((dates >= HOLDOUT_START) & (dates <= HOLDOUT_LAST_EVAL), dtype=bool)
    n_trials = count_trials(TRIALS_PATH)
    m = evaluate_variant(w, closes, billed, mask, n_trials)

    wt = tsmom(panel, 30).reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    mt = evaluate_variant(wt, closes, billed, mask, n_trials)

    res = {
        "approach": "A2", "evaluation": "HOLDOUT", "candidate": "A2-E38",
        "period": [str(dates[mask][0].date()), str(dates[mask][-1].date())],
        "n_days": int(mask.sum()),
        "sharpe": float(m["sharpe"]), "t": float(m["t_stat"]),
        "max_dd": float(m["max_drawdown"]), "total_return": float(m["total_return"]),
        "turnover": float(m["turnover"]), "sharpe_x2": float(m["sharpe_x2"]),
        "t_x2": float(m["t_x2"]), "dsr": float(m["dsr"]), "n_trials": int(n_trials),
        "tsmom_30": {"sharpe": float(mt["sharpe"]), "t": float(mt["t_stat"]),
                     "max_dd": float(mt["max_drawdown"]), "total_return": float(mt["total_return"])},
        "verdict": ("CONFIRME" if (m["sharpe"] > 0 and m["total_return"] > 0) else "NON CONFIRME"),
        "strong": bool(m["sharpe"] >= 0.8),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
