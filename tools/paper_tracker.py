#!/usr/bin/env python
"""OROCHI — suivi paper FORWARD des candidats (validation hors-échantillon future).

Le hold-out crypto (<= 2026-12-21) est consommé. Pour valider un candidat sur des
donnees jamais vues, on ne peut plus que regarder le FUTUR qui s'accumule :
ce script calcule, a chaque execution, la performance nette des candidats
pre-enregistres sur les jours >= FORWARD_START (premier jour apres le hold-out).

Aucun ordre reel n'est passe (paper only). Sortie : data/paper/forward.json
+ impression d'un resume.

Candidats (pre-enregistres) :
- TSMOM30 : socle.baselines.rules.tsmom(panel, 30) (baseline de reference).
- A2_E38 : approaches.a2_porteur.src.pipeline.build_weights(params A2-E38, f_{t+1}).
- SYS_E32 : composite (momentum 0.20 / carry 0.80 + overlay) — ajoute si instancie.

Usage :
    PY="C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe"
    "$PY" tools/paper_tracker.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a2_porteur.src.data import eligibility, load_panel, pivot  # noqa: E402
from approaches.a2_porteur.src.pipeline import build_weights  # noqa: E402
from socle.backtest.costs import CostModel  # noqa: E402
from socle.baselines.rules import tsmom  # noqa: E402
from socle.registry.trials import load_chain  # noqa: E402

FORWARD_START = pd.Timestamp("2026-12-22", tz="UTC")  # premier jour apres le hold-out
OUT = ROOT / "data" / "paper" / "forward.json"
A2_TRIALS = ROOT / "approaches" / "a2_porteur" / "trials.jsonl"


def _net_returns(w: pd.DataFrame, closes: pd.DataFrame, billed: pd.DataFrame,
                 cost: CostModel) -> pd.Series:
    """Meme convention que le moteur : net = gross - frais(turnover) - w.billed."""
    w = w.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    r = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w * r).sum(axis=1)
    dw = w.diff()
    if len(dw):
        dw.iloc[0] = w.iloc[0]
    fees = cost.trade_cost(dw.abs().sum(axis=1))
    fund = (w * billed.reindex(index=closes.index, columns=closes.columns)
            .fillna(0.0).astype(float)).sum(axis=1)
    return (gross - fees - fund).fillna(0.0)


def main() -> int:
    panel = load_panel()
    dates = pd.to_datetime(sorted(panel["ts"].unique()), utc=True)
    closes = pivot(panel, "close")
    funding = pivot(panel, "funding")
    elig = eligibility(panel).reindex(index=closes.index, columns=closes.columns).fillna(False)

    billed_next = funding.shift(-1)
    cost = CostModel(taker_bps=5.0, slippage_bps=1.0)

    # candidats
    cands: dict[str, pd.DataFrame] = {}
    cands["TSMOM30"] = tsmom(panel, 30).reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    entries = load_chain(A2_TRIALS).get("entries", [])
    e38 = [e for e in entries if e.get("id") == "A2-E38"]
    if e38:
        w, _billed = build_weights(dict(e38[0]["params"]), funding, closes, elig)
        cands["A2_E38"] = w

    fwd_mask = np.asarray(dates >= FORWARD_START, dtype=bool)
    out = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "forward_start": str(FORWARD_START.date()),
           "n_forward_days": int(fwd_mask.sum()),
           "candidates": {}}
    for name, w in cands.items():
        r = _net_returns(w, closes, billed_next, cost)
        rf = r[fwd_mask].dropna()
        if len(rf) == 0:
            out["candidates"][name] = {"n_days": 0, "sharpe": None, "total_return": None}
            continue
        sd = float(rf.std(ddof=1)) if len(rf) > 1 else 0.0
        out["candidates"][name] = {
            "n_days": int(len(rf)),
            "sharpe": (float(rf.mean() / sd * np.sqrt(365)) if sd > 0 else None),
            "total_return": float((1 + rf).prod() - 1),
            "mean_bps": float(rf.mean() * 1e4),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
