#!/usr/bin/env python
"""S0 — evalue les baselines OROCHI sur le panel crypto (walk-forward purge).

Sortie : reports/S0-baselines.md + reports/S0-baselines.json

Protocole :
- panel crypto_1d + funding_1d (PanelStore) ; derniere date (barre incomplete) exclue ;
- couts : taker 5 bps + slippage 1 bp, funding journalier facture ;
- stress : multiplicateur x1, x1.5, x2 ;
- walk-forward purge : train 365, test 90, embargo 7 (OOS = union des fenetres test) ;
- DSR avec n_trials = nombre de baselines evaluees.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.backtest.costs import CostModel  # noqa: E402
from socle.backtest.controls import random_weights  # noqa: E402
from socle.backtest.engine import run_panel_backtest  # noqa: E402
from socle.backtest.metrics import summarize_metrics  # noqa: E402
from socle.backtest.walkforward import purged_splits  # noqa: E402
from socle.baselines.rules import carry, equal_weight, nochange, reversal, tsmom  # noqa: E402
from socle.data.store import PanelStore  # noqa: E402

PROTO = {"train": 365, "test": 90, "embargo": 7}
STRESS = (1.0, 1.5, 2.0)


def load_panel(store_root: str = "data"):
    st = PanelStore(store_root)
    bars = st.read_panel("crypto_1d")
    try:
        fund = st.read_panel("funding_1d")
    except FileNotFoundError:
        fund = None
    if fund is not None and not fund.empty:
        fund = fund.rename(columns={"funding_rate": "funding"})
        bars = bars.merge(fund[["ts", "symbol", "funding"]], on=["ts", "symbol"], how="left")
    return bars


def oos_mask(n: int, train: int = PROTO["train"], test: int = PROTO["test"],
             embargo: int = PROTO["embargo"]) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for _ts, _te, ss, se in purged_splits(n, train, test, embargo):
        m[ss:se] = True
    return m


def eligibility(panel: pd.DataFrame, top: int = 50, min_history: int = 30,
                lookback: int = 30) -> pd.DataFrame:
    """Univers eligible : top-N par volume quote median 30j, avec >= min_history jours."""
    qv = panel.pivot_table(index="ts", columns="symbol", values="quote_volume", aggfunc="last").sort_index()
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False)


def _renorm(w: pd.DataFrame) -> pd.DataFrame:
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(den, axis=0).fillna(0.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data")
    ap.add_argument("--out", default="reports/S0-baselines.md")
    ap.add_argument("--top", type=int, default=50, help="taille de l'univers liquide (top par volume)")
    ap.add_argument("--min-history", type=int, default=30)
    ap.add_argument("--dev-end", default="2026-05-31", help="fin de la periode de developpement (hold-out exclu)")
    args = ap.parse_args(argv)

    panel = load_panel(args.store)
    dates = pd.to_datetime(sorted(panel["ts"].unique()), utc=True)
    # exclusion du hold-out (2026-06-01 -> 2026-12-21) et de la barre du jour
    dev_end = pd.Timestamp(args.dev_end, tz="UTC")
    dates = dates[dates <= dev_end]
    panel = panel[panel["ts"].isin(dates)].reset_index(drop=True)

    closes = panel.pivot_table(index="ts", columns="symbol", values="close", aggfunc="last").sort_index()
    funding_w = None
    if "funding" in panel.columns:
        funding_w = panel.pivot_table(index="ts", columns="symbol", values="funding", aggfunc="sum").sort_index()
    elig = eligibility(panel, top=args.top, min_history=args.min_history)

    symbols = list(closes.columns)
    raw_weights = {
        "equal_weight": equal_weight(panel),
        "tsmom_30": tsmom(panel, 30),
        "tsmom_90": tsmom(panel, 90),
        "reversal_5": reversal(panel, 5),
        "carry_7": carry(panel, 7),
        "random_5_5": random_weights(closes.index, symbols, n_long=5, n_short=5, seed=42),
    }
    weights = {}
    for k, w in raw_weights.items():
        ww = w.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
        ww = ww.where(elig, 0.0)
        weights[k] = _renorm(ww)
    n_trials = len(weights)
    mask = oos_mask(len(dates))

    base_cost = CostModel(taker_bps=5.0, slippage_bps=1.0)
    rows = []
    for name in weights:
        w = weights[name].reindex(index=closes.index, columns=closes.columns).fillna(0.0)
        rec = {"baseline": name, "n_trials": n_trials}
        for mult in STRESS:
            res = run_panel_backtest(w, closes, base_cost.scaled(mult), funding_daily=funding_w)
            r = res["returns"][mask]
            m = summarize_metrics(r, weights=w[mask], n_trials=n_trials)
            rec[f"sharpe_x{mult}"] = m["sharpe"]
            rec[f"t_x{mult}"] = m["t_stat"]
            if mult == 1.0:
                rec.update({"n_periods": m["n_periods"], "total_return": m["total_return"],
                            "max_drawdown": m["max_drawdown"], "dsr": m["dsr"],
                            "turnover": m.get("turnover", 0.0)})
        rows.append(rec)

    df = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps({"protocol": PROTO, "n_trials": n_trials,
                                     "n_dates": int(len(dates)),
                                     "first": str(dates[0]), "last": str(dates[-1]),
                                     "rows": rows}, indent=1), encoding="utf-8")

    lines = [
        "# OROCHI — S0 baselines (panel crypto 1d)",
        "",
        f"Dates : {dates[0].date()} -> {dates[-1].date()} ({len(dates)} jours) ; "
        f"{len(symbols)} symboles ; n_trials={n_trials}.",
        "Hold-out 2026-06-01 -> 2026-12-21 EXCLU (periode de developpement seule).",
        f"Univers eligible : top {args.top} par volume quote median 30 j, historique >= {args.min_history} j "
        f"(poids renormalises |w|=1 chaque jour).",
        f"Walk-forward purgé : train {PROTO['train']} / test {PROTO['test']} / embargo {PROTO['embargo']} "
        f"(OOS = union des fenêtres test, {int(mask.sum())} jours).",
        "Coûts : taker 5 bps + slippage 1 bp sur le turnover ; funding journalier facturé aux poids.",
        "",
        "| baseline | n | Sharpe net | t | DSR | maxDD | turnover | total return | Sharpe x1.5 | Sharpe x2 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['baseline']} | {r['n_periods']} | {r['sharpe_x1.0']:.3f} | {r['t_x1.0']:.2f} | "
            f"{r['dsr']:.3f} | {r['max_drawdown']:.3f} | {r['turnover']:.3f} | {r['total_return']:.3f} | "
            f"{r['sharpe_x1.5']:.3f} | {r['sharpe_x2.0']:.3f} |"
        )
    lines += ["", "Note : `random_5_5` change 5 longs / 5 shorts chaque jour (turnover eleve) ; "
                  "`equal_weight` est long-only ; `nochange` (0 position) n'est pas compté dans n_trials."]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(df.to_string(index=False))
    print(f"rapport -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
