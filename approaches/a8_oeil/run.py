#!/usr/bin/env python
"""A8 « L'Œil » — evaluation reproductible (walk-forward purge, couts 5+1 bps, funding).

Usage :
    "$PY" approaches/a8_oeil/run.py --out reports/A8.json
    "$PY" -m approaches.a8_oeil.run --out reports/A8.json

Pre-requis : `trials.jsonl` pre-enregistre (chaine de hash verifiee avant tout calcul) ;
donnees intraday 5m dans D:/OROCHI/data/intraday_a8/ (cf. scripts/fetch_intraday.py).
Le panel quotidien et l'intraday sont strictement tronques a ts <= 2026-05-31
(le hold-out final 2026-06-01 -> 2026-12-21 n'est jamais lu).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from socle.backtest.controls import random_weights  # noqa: E402
from socle.baselines.rules import tsmom  # noqa: E402
from socle.registry.trials import count_trials, verify_chain  # noqa: E402

from src.evaluate import (COSTS, CUTOFF, EVAL_START, PROTO, STRESS,  # noqa: E402
                          eligibility, evaluate_weights, load_daily, oos_mask,
                          pivot, verdict_for)
from src.features import build_daily_panel, feature_frames  # noqa: E402
from src.ml import ml_fold_weights  # noqa: E402
from src.signal import apply_eligibility, composite, quantile_weights, smooth_weights  # noqa: E402

PRIMARY = "A8-E04"

#: Les 9 essais pre-enregistres (cf. trials.jsonl). Chacun est evalue tel quel.
TRIAL_SPECS: dict[str, dict] = {
    "A8-E01": {"famille": "flow", "spec": {"imb_4h": 1, "imb_1d": 1, "cvd_z": 1, "close_vwap_4h": 1},
               "smooth": 1, "frac": 0.2},
    "A8-E02": {"famille": "flow", "spec": {"imb_4h": -1, "imb_1d": -1, "cvd_z": -1, "close_vwap_4h": -1},
               "smooth": 1, "frac": 0.2},
    "A8-E03": {"famille": "flow_slow", "spec": {"cvd3_z": 1, "imb_3d": 1, "close_vwap_1d": 1},
               "smooth": 1, "frac": 0.2},
    "A8-E04": {"famille": "flow_slow", "spec": {"cvd3_z": 1, "imb_3d": 1, "mom_4h": 1},
               "smooth": 10, "frac": 0.2},
    "A8-E05": {"famille": "flow_slow", "spec": {"cvd3_z": 1, "imb_3d": 1, "close_vwap_1d": 1},
               "smooth": 10, "frac": 0.2},
    "A8-E06": {"famille": "flow_slow", "spec": {"imb_3d": -1, "imb_1d": -1, "imb_4h": -1},
               "smooth": 10, "frac": 0.2},
    "A8-E07": {"famille": "activity", "spec": {"qvol_z": -1, "trades_z": -1, "rv_z": -1},
               "smooth": 1, "frac": 0.2},
    "A8-E08": {"famille": "range", "spec": {"range_4h": -1, "range_1d": -1, "imb_12b": -1},
               "smooth": 1, "frac": 0.2},
    "A8-E09": {"famille": "ml", "ml": True, "smooth": 5, "frac": 0.2},
}
FRAC = 0.2
MIN_NAMES = 10
MAX_SIDE = 8


def compute_weights(trial_id: str, frames: dict[str, pd.DataFrame], closes: pd.DataFrame,
                    elig: pd.DataFrame) -> pd.DataFrame:
    sp = TRIAL_SPECS[trial_id]
    if sp.get("ml"):
        raw = ml_fold_weights(frames, closes, train=PROTO["train"], test=PROTO["test"],
                              embargo=PROTO["embargo"], frac=sp["frac"], smooth=sp["smooth"],
                              min_names=MIN_NAMES, max_side=MAX_SIDE)
    else:
        score = composite(frames, sp["spec"])
        raw = quantile_weights(score, frac=sp["frac"], min_names=MIN_NAMES, max_side=MAX_SIDE)
        raw = smooth_weights(raw, sp["smooth"])
    w = apply_eligibility(raw, elig)
    # poids uniquement sur les symboles disposant de features intraday
    return w.reindex(index=closes.index, columns=closes.columns).fillna(0.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="D:/OROCHI/data")
    ap.add_argument("--intraday", default="D:/OROCHI/data/intraday_a8")
    ap.add_argument("--trials", default=str(HERE / "trials.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "A8.json"))
    ap.add_argument("--no-cache", action="store_true", help="recalcule les features depuis bars5m")
    args = ap.parse_args(argv)

    t0 = time.time()
    trials_path = Path(args.trials)
    if not trials_path.exists():
        raise SystemExit(f"trials.jsonl absent ({trials_path}) : pre-enregistrer avant d'evaluer")
    if not verify_chain(trials_path):
        raise SystemExit("chaine trials.jsonl invalide (hash mismatch)")
    n_trials = count_trials(trials_path)
    chain = json.loads(trials_path.read_text(encoding="utf-8"))
    registered = [e["id"] for e in chain["entries"]]
    missing = [t for t in TRIAL_SPECS if t not in registered]
    if missing:
        raise SystemExit(f"essais non pre-enregistres: {missing}")
    if PRIMARY not in registered:
        raise SystemExit(f"trial primaire {PRIMARY} absent de trials.jsonl")

    intraday_dir = Path(args.intraday)
    cache = None if args.no_cache else (intraday_dir / "daily_features.parquet")
    panel = build_daily_panel(intraday_dir / "bars5m", cache=cache)
    panel["ts"] = pd.to_datetime(panel["ts"], utc=True)
    panel = panel[panel["ts"] <= CUTOFF]
    frames = feature_frames(panel)
    all_dates = pd.DatetimeIndex(frames["tbr_1d"].index)
    all_dates = all_dates[(all_dates >= EVAL_START) & (all_dates <= CUTOFF)]
    intraday_symbols = sorted(frames["tbr_1d"].columns)

    bars, fund = load_daily(args.store)
    dates = all_dates[all_dates.isin(pd.DatetimeIndex(sorted(bars["ts"].unique())))]
    frames = {k: v.reindex(index=dates) for k, v in frames.items()}
    closes = pivot(bars, "close").reindex(index=dates)
    funding_w = pivot(fund, "funding").reindex(index=dates)
    elig = eligibility(bars).reindex(index=dates, columns=closes.columns).fillna(False)
    print(f"[A8] {len(dates)} jours {dates[0].date()} -> {dates[-1].date()} ; "
          f"{len(intraday_symbols)} symboles intraday ; n_trials={n_trials}")

    n = len(dates)
    mask = oos_mask(n, PROTO["train"], PROTO["test"], PROTO["embargo"])
    print(f"[A8] OOS = union test purge : {int(mask.sum())} jours "
          f"({dates[mask][0].date()} -> {dates[mask][-1].date()})")

    results: dict[str, dict] = {}
    for tid in TRIAL_SPECS:
        w = compute_weights(tid, frames, closes, elig)
        rec = evaluate_weights(w, closes, funding_w, mask, n_trials=n_trials,
                               costs=COSTS, stress=STRESS)
        rec["spec"] = "ML LightGBM" if TRIAL_SPECS[tid].get("ml") else TRIAL_SPECS[tid]["spec"]
        rec["smooth"] = TRIAL_SPECS[tid]["smooth"]
        results[tid] = rec
        print(f"  {tid}  sharpe={rec['sharpe_oos']:6.3f} t={rec['t']:5.2f} dsr={rec['dsr']:.3f} "
              f"dd={rec['max_drawdown']:.3f} turn={rec['turnover']:.3f} x2={rec['sharpe_x2']:6.3f}")

    # --- references sur la meme periode et le meme univers eligible ---
    panel_eval = bars[bars["ts"].isin(dates)].reset_index(drop=True)
    w_mom = tsmom(panel_eval, 30)
    w_mom = apply_eligibility(w_mom.reindex(index=dates, columns=closes.columns), elig)
    tsmom_rec = evaluate_weights(w_mom, closes, funding_w, mask, n_trials=n_trials,
                                 costs=COSTS, stress=STRESS)
    w_rnd = random_weights(dates, list(closes.columns), n_long=5, n_short=5, seed=42)
    w_rnd = apply_eligibility(w_rnd, elig)
    rnd_rec = evaluate_weights(w_rnd, closes, funding_w, mask, n_trials=n_trials,
                               costs=COSTS, stress=STRESS)
    print(f"  tsmom_30 (meme periode) sharpe={tsmom_rec['sharpe_oos']:.3f} t={tsmom_rec['t']:.2f} "
          f"turn={tsmom_rec['turnover']:.3f}")
    print(f"  random_5_5 (meme periode) sharpe={rnd_rec['sharpe_oos']:.3f}")

    primary = results[PRIMARY]
    verdict, chk = verdict_for(primary, tsmom_rec,
                               checks={"bat_random_5_5": bool(primary["sharpe_oos"] > rnd_rec["sharpe_oos"])})
    noted = [e for e in chain["entries"] if e["id"] == PRIMARY]
    out = {
        "approach": "A8",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "primary_trial": PRIMARY,
        "sharpe_oos": round(float(primary["sharpe_oos"]), 4),
        "t": round(float(primary["t"]), 4),
        "dsr": round(float(primary["dsr"]), 4),
        "max_dd": round(float(primary["max_drawdown"]), 4),
        "sharpe_x2": round(float(primary["sharpe_x2"]), 4),
        "sharpe_x15": round(float(primary["sharpe_x1.5"]), 4),
        "t_x2": round(float(primary["t_x2.0"]), 4),
        "turnover": round(float(primary["turnover"]), 4),
        "total_return_oos": round(float(primary["total_return"]), 4),
        "n_periods_oos": int(primary["n_periods"]),
        "thresholds": {
            "sharpe>=0.8": 0.8, "t>=2": 2.0, "dsr>=0.95": 0.95,
            "max_dd<0.25": 0.25, "sharpe_x2>=0.8": 0.8,
        },
        "checks": chk,
        "trials": {k: {kk: (round(float(vv), 4) if isinstance(vv, (int, float, np.floating)) else vv)
                       for kk, vv in v.items()} for k, v in results.items()},
        "tsmom_30_same_period": {k: round(float(v), 4) for k, v in tsmom_rec.items()},
        "random_5_5_same_period": {k: round(float(v), 4) for k, v in rnd_rec.items()},
        "data": {
            "intraday": "Binance USDT-M 5m, D:/OROCHI/data/intraday_a8/bars5m",
            "symbols": intraday_symbols,
            "n_symbols": len(intraday_symbols),
            "first_date": str(dates[0].date()),
            "last_date": str(dates[-1].date()),
            "cutoff_utc": str(CUTOFF),
            "holdout_untouched": "2026-06-01 -> 2026-12-21 jamais lu",
            "n_days": int(n),
            "oos_days": int(mask.sum()),
        },
        "protocol": {"walkforward": PROTO, "costs_bps": COSTS, "stress": list(STRESS),
                     "eligibility": "top50 quote_volume median 30j, hist>=30j, |w| renormalise",
                     "funding": "funding_1d facture aux poids"},
        "notes": (noted[0].get("hypothese", "") if noted else ""),
        "runtime_s": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[A8] verdict={verdict} checks={chk}")
    print(f"[A8] -> {out_path} ({out['runtime_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
