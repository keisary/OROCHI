"""OROCHI A4 « Le Filtre » — run reproductible.

Usage : "$PY" -m approaches.a4_filtre.run --out reports/A4.json
        (ou "$PY" approaches/a4_filtre/run.py)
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

from socle.backtest.walkforward import purged_splits  # noqa: E402
from socle.registry.trials import count_trials, verify_chain  # noqa: E402

from approaches.a4_filtre.src.evaluate import (  # noqa: E402
    EMBARGO, TEST, TRAIN, evaluate_weights, gate_checks, oos_mask,
)
from approaches.a4_filtre.src.features import signal_frame  # noqa: E402
from approaches.a4_filtre.src.labels import barrier_sigma, labels_frame  # noqa: E402
from approaches.a4_filtre.src.meta import (  # noqa: E402
    MODEL_PARAMS, select_and_size, walk_forward_predict, weights_from_selection,
)
from approaches.a4_filtre.src.panel import (  # noqa: E402
    DEFAULT_STORE, DEV_END, eligibility, exclude_last_bar, load_panel, pivot,
    truncate_dev,
)

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"
HORIZON = 14
K_BARRIER = 1.5
LOOKBACK_SIGNAL = 30
# Essais pré-enregistrés dans trials.jsonl (id -> seuil de probabilité).
TRIALS = [("A4-E01", 0.55), ("A4-E02", 0.60)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=DEFAULT_STORE)
    ap.add_argument("--out", default=str(ROOT / "reports" / "A4.json"))
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--min-history", type=int, default=30)
    args = ap.parse_args(argv)

    n_trials = count_trials(TRIALS_PATH)
    if n_trials < 1 or not verify_chain(TRIALS_PATH):
        raise SystemExit("trials.jsonl manquant ou chaîne invalide : pré-enregistrer avant de run")

    panel = load_panel(args.store)
    panel, _ = exclude_last_bar(panel)          # retire la barre en cours 2026-12-22
    panel = truncate_dev(panel, DEV_END)        # hold-out 2026-06-01+ interdit en Phase 2
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(panel["ts"], utc=True).unique()))
    if dates[-1] > pd.Timestamp(DEV_END, tz="UTC"):
        raise SystemExit(f"fuite hold-out : dernière date {dates[-1]}")

    closes = pivot(panel, "close")
    highs = pivot(panel, "high")
    lows = pivot(panel, "low")
    qv = pivot(panel, "quote_volume")
    tbq = pivot(panel, "taker_buy_quote")
    funding_w = pivot(panel, "funding", agg="sum") if "funding" in panel.columns else None
    elig = eligibility(panel, top=args.top, min_history=args.min_history)

    # signaux primaires tsmom_30 + features causales
    sig = signal_frame(closes, qv, tbq, funding_w, elig, lookback_signal=LOOKBACK_SIGNAL)
    sig["date_idx"] = sig["date_idx"].astype(int)

    # labels triple-barrière (chemin high/low futur, horizon 14, k=1.5)
    side_wide = pd.DataFrame(
        np.sign((closes / closes.shift(LOOKBACK_SIGNAL) - 1.0).to_numpy()),
        index=closes.index, columns=closes.columns,
    ).fillna(0.0)
    sigma = barrier_sigma(closes.pct_change(), window=20, horizon=HORIZON)
    lab_wide = labels_frame(closes, highs, lows, side_wide, sigma, horizon=HORIZON, k=K_BARRIER)
    mi = pd.MultiIndex.from_arrays([sig["ts"], sig["symbol"]])
    sig["label"] = lab_wide.stack().reindex(mi).to_numpy()

    # walk-forward purgé : train 365 / test 90 / embargo 7 sur les dates de dev
    n = len(dates)
    splits = list(purged_splits(n, TRAIN, TEST, EMBARGO))
    prob = walk_forward_predict(sig, splits, horizon=HORIZON, params=MODEL_PARAMS)
    mask = oos_mask(n)
    n_oos = int(mask.sum())

    results = []
    for tid, thr in TRIALS:
        sel = select_and_size(sig, prob, thr)
        w = weights_from_selection(sel, dates, closes.columns)
        met = evaluate_weights(w, closes, funding_w, mask, n_trials=n_trials)
        gates = gate_checks(met)
        results.append({
            "id": tid,
            "threshold": thr,
            "n_signals_selected": int(len(sel)),
            "frac_days_invested": float((w.abs().sum(axis=1) > 0).loc[dates[mask]].mean()),
            **met,
            "gates": gates,
            "go": bool(all(gates.values())),
        })
        print(f"{tid} thr={thr}: sharpe={met['sharpe_oos']:.3f} t={met['t']:.2f} "
              f"dsr={met['dsr']:.3f} maxdd={met['max_dd']:.3f} x2={met['sharpe_x2']:.3f} "
              f"turn={met['turnover']:.3f} sel={len(sel)}")

    best = max(results, key=lambda r: r["sharpe_oos"])
    verdict = "GO" if best["go"] else "NO-GO"

    failed = [k for k, v in best["gates"].items() if not v]
    notes = (
        f"tsmom_30 filtré par méta LightGBM (triple-barrière H=14, k=1.5, high/low, "
        f"purge labels t+H<test_start). Meilleur essai {best['id']} seuil={best['threshold']}. "
        f"Échecs: {', '.join(failed) if failed else 'aucun'}. "
        f"Dev <= {DEV_END} ({n} dates, OOS {n_oos} j), hold-out non touché."
    )
    payload = {
        "approach": "A4",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "sharpe_oos": round(float(best["sharpe_oos"]), 4),
        "t": round(float(best["t"]), 4),
        "dsr": round(float(best["dsr"]), 4),
        "max_dd": round(float(best["max_dd"]), 4),
        "sharpe_x2": round(float(best["sharpe_x2"]), 4),
        "turnover": round(float(best["turnover"]), 4),
        "best_trial": best["id"],
        "threshold": best["threshold"],
        "total_return": round(float(best["total_return"]), 4),
        "n_dates": int(n),
        "n_oos_periods": int(n_oos),
        "dev_end": DEV_END,
        "trials": results,
        "notes": notes,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"verdict={verdict} n_trials={n_trials} n_oos={n_oos} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
