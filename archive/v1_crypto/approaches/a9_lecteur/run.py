#!/usr/bin/env python
"""A9 Le Lecteur — évaluation walk-forward purgée du signal de sentiment FNG.

Usage :
    "$PY" -m approaches.a9_lecteur.run --out reports/A9.json
    "$PY" approaches/a9_lecteur/run.py

Le hold-out final 2026-06-01 -> 2026-12-21 n'est jamais lu : le panel est tronqué
à 2026-05-31 avant features, labels, splits et évaluation.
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

from approaches.a9_lecteur.src.sentiment import fng_features, load_fng_csv  # noqa: E402
from approaches.a9_lecteur.src.strategy import (  # noqa: E402
    COST,
    DEV_CUTOFF,
    EMBARGO,
    LOOKBACK,
    MIN_HISTORY,
    TEST,
    TOP,
    TRAIN,
    eligibility,
    evaluate_weights,
    level_signal,
    load_panel,
    oos_mask,
    passes_all_thresholds,
    pivot_closes,
    pivot_funding,
    regime_signal,
    signed_basket_weights,
    truncate_dev,
    walkforward_logistic_signal,
)
from socle.backtest.controls import random_weights  # noqa: E402
from socle.baselines.rules import carry, equal_weight, reversal, tsmom  # noqa: E402
from socle.registry.trials import load_chain, verify_chain  # noqa: E402

PRIMARY = "A9-E01"


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def _renorm(w: pd.DataFrame) -> pd.DataFrame:
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(den, axis=0).fillna(0.0)


def build_baselines(panel: pd.DataFrame, closes: pd.DataFrame, elig: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Baselines S0 recalculées sur la fenêtre développement (référence seulement)."""
    raw = {
        "equal_weight": equal_weight(panel),
        "tsmom_30": tsmom(panel, 30),
        "tsmom_90": tsmom(panel, 90),
        "reversal_5": reversal(panel, 5),
        "carry_7": carry(panel, 7),
        "random_5_5": random_weights(closes.index, list(closes.columns), n_long=5, n_short=5, seed=42),
    }
    out = {}
    for name, w in raw.items():
        ww = w.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
        ww = _renorm(ww.where(elig, 0.0))
        out[name] = ww
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A9 Le Lecteur — évaluation OOS développement")
    ap.add_argument("--store", default="D:/OROCHI/data")
    ap.add_argument("--out", default="reports/A9.json")
    ap.add_argument("--trials", default="approaches/a9_lecteur/trials.jsonl")
    ap.add_argument("--fng", default="approaches/a9_lecteur/data/fng_history.csv")
    args = ap.parse_args(argv)

    trials_path = _resolve(args.trials)
    if not trials_path.exists():
        raise SystemExit(f"trials.jsonl introuvable: {trials_path}")
    if not verify_chain(trials_path):
        raise SystemExit("chaine de pré-enregistrement invalide")
    entries = load_chain(trials_path).get("entries", [])
    n_trials = len(entries)
    if n_trials == 0:
        raise SystemExit("aucun essai pré-enregistré : lancer preregister_trials.py d'abord")
    registered_ids = [str(e.get("id")) for e in entries]

    panel = truncate_dev(load_panel(args.store), DEV_CUTOFF)
    panel["ts"] = pd.to_datetime(panel["ts"], utc=True)
    dates = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    closes = pivot_closes(panel)
    funding_w = pivot_funding(panel)
    elig = eligibility(panel, top=TOP, min_history=MIN_HISTORY, lookback=LOOKBACK)
    mask = oos_mask(len(dates), train=TRAIN, test=TEST, embargo=EMBARGO)

    fng = load_fng_csv(_resolve(args.fng))
    # toute observation FNG postérieure au cutoff est écartée avant features
    fng = fng.loc[fng.index <= pd.Timestamp(DEV_CUTOFF, tz="UTC")]
    feat = fng_features(fng, closes.index)

    signals: dict[str, pd.Series] = {
        "A9-E01": regime_signal(feat["fng_z"], mode="long_only", threshold=0.0),
        "A9-E02": regime_signal(feat["fng_z"], mode="long_short", threshold=0.0),
        "A9-E03": level_signal(feat["fng_value"], low=25.0, high=75.0),
        "A9-E04": walkforward_logistic_signal(
            feat[["fng_score", "fng_smooth", "fng_z", "fng_delta7"]],
            closes, elig, train=TRAIN, test=TEST, embargo=EMBARGO,
        ),
    }
    if set(signals) != set(registered_ids):
        raise SystemExit(f"essais enregistrés {registered_ids} != essais évalués {sorted(signals)}")

    results: dict[str, dict] = {}
    for tid, sig in signals.items():
        w = signed_basket_weights(sig, elig)
        results[tid] = evaluate_weights(w, closes, funding_w, mask, n_trials=n_trials, cost=COST)

    primary = results[PRIMARY]
    verdict = "GO" if passes_all_thresholds(primary) else "NO-GO"

    baselines = {}
    for name, bw in build_baselines(panel, closes, elig).items():
        baselines[name] = evaluate_weights(bw, closes, funding_w, mask, n_trials=n_trials, cost=COST)

    best_id = max(results, key=lambda k: results[k]["sharpe_oos"])
    oos_dates = dates[mask]
    notes = (
        f"Primaire {PRIMARY} (régime FNG z>0 long-only top-50) ; "
        f"meilleur essai {best_id} (Sharpe {results[best_id]['sharpe_oos']:.3f}) ; "
        f"n_trials={n_trials} ; OOS développement {int(mask.sum())} j "
        f"({oos_dates[0].date()}..{oos_dates[-1].date()}) ; "
        f"hold-out 2026-06-01..2026-12-21 non lu ; "
        "sentiment historique = Fear & Greed (proxy global, pas d'actif-spécifique) ; "
        "GDELT/RSS récents non évaluables (couvrent le hold-out)."
    )

    out = {
        "approach": "A9",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "sharpe_oos": round(primary["sharpe_oos"], 6),
        "t": round(primary["t"], 6),
        "dsr": round(primary["dsr"], 6),
        "max_dd": round(primary["max_dd"], 6),
        "sharpe_x2": round(primary["sharpe_x2"], 6),
        "turnover": round(primary["turnover"], 6),
        "notes": notes,
        "primary_trial": PRIMARY,
        "trials": {k: {kk: round(float(vv), 6) for kk, vv in v.items()} for k, v in results.items()},
        "baselines_dev_reference": {
            k: {kk: round(float(vv), 6) for kk, vv in v.items()} for k, v in baselines.items()
        },
        "meta": {
            "store": str(args.store),
            "fng_csv": str(args.fng),
            "cutoff": DEV_CUTOFF,
            "first_date": str(dates[0].date()),
            "last_date": str(dates[-1].date()),
            "n_dates": int(len(dates)),
            "oos_days": int(mask.sum()),
            "oos_start": str(oos_dates[0].date()),
            "oos_end": str(oos_dates[-1].date()),
            "universe": {"top": TOP, "min_history": MIN_HISTORY, "lookback": LOOKBACK},
            "protocol": {"train": TRAIN, "test": TEST, "embargo": EMBARGO},
            "cost": {"taker_bps": COST.taker_bps, "slippage_bps": COST.slippage_bps},
            "fng_coverage": float(feat["fng_z"].notna().mean()),
            "holdout_untouched": "panel tronqué <= 2026-05-31 (hold-out 2026-06-01..2026-12-21 non lu)",
            "fng_source": "alternative.me Fear & Greed, 2018-02-01..2026-05-31 (cache local)",
            "other_sources": "GDELT DOC (~3 mois) / RSS / CoinGecko trending : pas d'historique développement",
        },
    }

    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"A9 verdict={verdict} n_trials={n_trials} OOS={int(mask.sum())} j")
    print(pd.DataFrame(results).T.round(3).to_string())
    print("--- baselines (dev, référence) ---")
    print(pd.DataFrame(baselines).T[["sharpe_oos", "t", "max_dd", "turnover"]].round(3).to_string())
    print(f"-> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
