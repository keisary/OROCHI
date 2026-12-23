#!/usr/bin/env python
"""A3 — Le Trend (Deep Momentum Network) : run reproductible.

Usage (depuis la racine du worktree) :
    PY313 -m approaches.a3_trend.run --out reports/A3.json

Protocole :
- panel crypto_1d + funding_1d tronque au 2026-05-31 UTC inclus (hold-out exclu) ;
- univers juge : top 50 par volume quote median 30 j, historique >= 30 j ;
- features causales 60 j (5 features) -> LSTM(32) -> score -> poids tanh centres |w|_1=1 ;
- un LSTM par fold walk-forward purge (train 365 / test 90 / embargo 7), seed 42+k ;
- couts juge 6 bps sur turnover + funding journalier ; stress couts x1.5 / x2 ;
- OOS = union des fenetres test (dates <= 2026-05-31).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a3_trend.src.features import (  # noqa: E402
    DEV_END, FEATURE_NAMES, SEQ_LEN, build_features, load_dev_panel,
)
from approaches.a3_trend.src.train import HP  # noqa: E402
from approaches.a3_trend.src.walkforward import oos_mask, run_walkforward  # noqa: E402
from socle.backtest.costs import CostModel  # noqa: E402
from socle.backtest.engine import run_panel_backtest  # noqa: E402
from socle.backtest.metrics import summarize_metrics  # noqa: E402
from socle.baselines.rules import tsmom  # noqa: E402
from socle.registry.trials import count_trials  # noqa: E402

STRESS = (1.0, 1.5, 2.0)


def _renorm(w: pd.DataFrame) -> pd.DataFrame:
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(den, axis=0).fillna(0.0)


def _summ(returns: pd.Series, weights: pd.DataFrame, mask: np.ndarray, n_trials: int) -> dict:
    return summarize_metrics(returns[mask], weights=weights[mask], n_trials=n_trials)


def tsmom_dev_reference(panel: pd.DataFrame, closes: pd.DataFrame, elig: pd.DataFrame,
                        funding_w: pd.DataFrame | None, mask: np.ndarray) -> dict:
    """Reference tsmom_30 recalculee sur l'OOS de developpement (<= 2026-05-31), memes couts."""
    w = tsmom(panel, 30).reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    w = _renorm(w.where(elig, 0.0))
    res = run_panel_backtest(w, closes, CostModel(taker_bps=5.0, slippage_bps=1.0),
                             funding_daily=funding_w, n_trials=6)
    m = _summ(res["returns"], w, mask, n_trials=6)
    return {"sharpe": m["sharpe"], "t": m["t_stat"], "max_dd": m["max_drawdown"],
            "turnover": m.get("turnover", 0.0)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="D:/OROCHI/data")
    ap.add_argument("--out", default="reports/A3.json")
    ap.add_argument("--trials", default="approaches/a3_trend/trials.jsonl")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-cost-bps", type=float, default=6.0,
                    help="cout par unite de turnover dans la perte d'entrainement (bps)")
    ap.add_argument("--turnover-penalty", type=float, default=0.0005)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.time()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"device={device} torch={torch.__version__}")

    panel = load_dev_panel(args.store)
    ts = pd.to_datetime(panel["ts"], utc=True)
    dates = pd.DatetimeIndex(sorted(ts.unique()))
    print(f"panel dev: {panel.shape[0]} lignes, {panel['symbol'].nunique()} symboles, "
          f"{len(dates)} dates {dates[0].date()} -> {dates[-1].date()} (hold-out > {DEV_END.date()} exclu)")
    assert dates[-1] <= DEV_END and dates[-1] >= pd.Timestamp("2026-05-31", tz="UTC")

    feats = build_features(panel)
    print(f"features: X={feats.X.shape} ({FEATURE_NAMES}) seq_len={SEQ_LEN}")
    n_trials = count_trials(args.trials)
    print(f"n_trials (preregistres) = {n_trials}")
    assert n_trials >= 1, "preregister l'essai avant d'evaluer"

    hp = HP(hidden=args.hidden, epochs=args.epochs, seed=args.seed,
            cost_rate=float(args.train_cost_bps) / 10_000.0,
            turnover_penalty=float(args.turnover_penalty))
    weights_np, folds = run_walkforward(feats, hp, device=device, verbose=True)

    closes = pd.DataFrame(feats.closes, index=feats.dates, columns=feats.symbols)
    funding_w = pd.DataFrame(feats.fund, index=feats.dates, columns=feats.symbols)
    elig_df = pd.DataFrame(feats.elig, index=feats.dates, columns=feats.symbols)
    w = pd.DataFrame(weights_np, index=feats.dates, columns=feats.symbols).fillna(0.0)

    n = len(feats.dates)
    mask = oos_mask(n)
    print(f"OOS: {int(mask.sum())} jours, {feats.dates[mask][0].date()} -> {feats.dates[mask][-1].date()}, "
          f"{len(folds)} folds")

    base_cost = CostModel(taker_bps=5.0, slippage_bps=1.0)
    stress = {}
    primary = None
    for mult in STRESS:
        res = run_panel_backtest(w, closes, base_cost.scaled(mult), funding_daily=funding_w,
                                 n_trials=n_trials)
        m = _summ(res["returns"], w, mask, n_trials=n_trials)
        stress[f"x{mult}"] = m
        if mult == 1.0:
            primary = m
    assert primary is not None

    ref = tsmom_dev_reference(panel, closes, elig_df, funding_w, mask)

    sharpe = float(primary["sharpe"])
    tstat = float(primary["t_stat"])
    dsr = float(primary["dsr"])
    maxdd = float(primary["max_drawdown"])
    sharpe_x2 = float(stress["x2.0"]["sharpe"])
    sharpe_x15 = float(stress["x1.5"]["sharpe"])
    turn = float(primary.get("turnover", 0.0))

    seuils = {
        "sharpe_oos>=0.8": bool(sharpe >= 0.8),
        "t>=2": bool(tstat >= 2.0),
        "dsr>=0.95": bool(dsr >= 0.95),
        "max_dd<0.25": bool(maxdd < 0.25),
        "sharpe_x2>=0.8": bool(sharpe_x2 >= 0.8),
        "bat_tsmom_30": bool(sharpe > 0.80),
        "bat_random_5_5": bool(sharpe > -0.88),
    }
    verdict = "GO" if all(seuils.values()) else "NO-GO"

    out = {
        "approach": "A3",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "sharpe_oos": sharpe,
        "t": tstat,
        "dsr": dsr,
        "max_dd": maxdd,
        "sharpe_x2": sharpe_x2,
        "sharpe_x15": sharpe_x15,
        "turnover": turn,
        "total_return": float(primary["total_return"]),
        "n_periods": int(primary["n_periods"]),
        "oos_start": str(feats.dates[mask][0].date()),
        "oos_end": str(feats.dates[mask][-1].date()),
        "n_dates": int(n),
        "n_symbols": int(feats.S),
        "n_folds": int(len(folds)),
        "seuils": seuils,
        "hp": hp.to_dict(),
        "features": FEATURE_NAMES,
        "stress": {k: {"sharpe": float(v["sharpe"]), "t": float(v["t_stat"]),
                       "max_dd": float(v["max_drawdown"])} for k, v in stress.items()},
        "tsmom30_dev_ref": ref,
        "folds": folds,
        "notes": (
            "Panel tronque <= 2026-05-31 UTC (hold-out 2026-06-01->2026-12-21 jamais touche). "
            "OOS = union des fenetres test 365/90/7 sur dates dev. "
            "DSR calcule avec n_trials preregistres. "
            f"Reference tsmom_30 recalculee sur le meme OOS dev : Sharpe {ref['sharpe']:.3f}."
        ),
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("approach", "verdict", "n_trials", "sharpe_oos", "t",
                                          "dsr", "max_dd", "sharpe_x2", "turnover")}, indent=1))
    print(f"-> {out_path} ({out['elapsed_sec']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
