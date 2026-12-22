"""Diagnostic A1 (attribution couts/funding, Sharpe brut) — meme config que les essais.

N'est PAS un essai supplementaire : decompose les rendements des configs deja
pre-enregistrees (E01, E03) pour expliquer pourquoi elles passent ou non.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a1_classeur.src import pipeline as pl  # noqa: E402
from approaches.a1_classeur.src.features import DATA_ROOT  # noqa: E402
from approaches.a1_classeur.src.portfolio import (CostModel, evaluate_weights,  # noqa: E402
                                                  weights_from_scores)
from socle.backtest.engine import run_panel_backtest  # noqa: E402
from socle.backtest.metrics import max_drawdown, sharpe, summarize_metrics, t_stat, turnover  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
TRIAL_BY_ID = {t["id"]: t for t in pl.TRIALS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", default=["A1-E01", "A1-E03"])
    ap.add_argument("--store", default=DATA_ROOT)
    ap.add_argument("--out", default=str(HERE / "diagnostics.json"))
    args = ap.parse_args(argv)

    ds = pl.prepare(args.store)
    out = {}
    for tid in args.ids:
        t = TRIAL_BY_ID[tid]
        cache_path = CACHE / f"scores_{t['model']}_h{t['h']}.parquet"
        if cache_path.exists():
            scores = __import__("pandas").read_parquet(cache_path)
        else:
            scores = pl.scores_for(ds, t["model"], int(t["h"]))
            CACHE.mkdir(parents=True, exist_ok=True)
            scores.to_parquet(cache_path)
        w = weights_from_scores(scores, ds.eligible, mode=t["weight_mode"])
        w = w.reindex(index=ds.closes.index, columns=ds.closes.columns).fillna(0.0)
        mask = ds.mask
        net = run_panel_backtest(w, ds.closes, CostModel(5.0, 1.0), funding_daily=ds.funding_w)
        gross = run_panel_backtest(w, ds.closes, CostModel(0.0, 0.0), funding_daily=None)
        r_net = net["returns"][mask]
        r_gross = gross["returns"][mask]
        r_x2 = run_panel_backtest(w, ds.closes, CostModel(10.0, 2.0), funding_daily=ds.funding_w)["returns"][mask]
        # attribution : couts et funding separement (drag positif = cout)
        costs_only = run_panel_backtest(w, ds.closes, CostModel(5.0, 1.0), funding_daily=None)["returns"][mask]
        r_gross = gross["returns"][mask]
        rec = {
            "id": tid, "name": t["name"], "turnover": float(turnover(w[mask])),
            "sharpe_net": float(sharpe(r_net)), "t_net": float(t_stat(r_net)),
            "sharpe_gross": float(sharpe(r_gross)), "t_gross": float(t_stat(r_gross)),
            "sharpe_x2": float(sharpe(r_x2)),
            "gross_avg_bps_day": float(r_gross.mean() * 1e4),
            "fees_avg_bps_day": float((r_gross - costs_only).mean() * 1e4),
            "funding_avg_bps_day": float((costs_only - r_net).mean() * 1e4),
            "net_avg_bps_day": float(r_net.mean() * 1e4),
            "dd_net": float(max_drawdown((1 + r_net).cumprod())),
            "dd_gross": float(max_drawdown((1 + r_gross).cumprod())),
            "n_periods": int(mask.sum()),
        }
        out[tid] = rec
        print(json.dumps(rec, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
