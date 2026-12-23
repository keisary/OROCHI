"""Diagnostic v0 de l'approche A4 « Le Filtre » (analytique, sans nouvel essai).

Reproduit la configuration A4-E01 (seuil 0.55) et mesure :
  - concentration du book (noms/jour, max|w|, HHI), exposition, turnover ;
  - episodes de drawdown (dates, amplitude, attribution) ;
  - Sharpe par sous-periode (v0 et tsmom_30) ;
  - calibration de p(win) (AUC, fiabilite, taux de succes par decile) ;
  - base rate du label triple-barriere par annee.

Sortie : approaches/a4_filtre/diagnostics.json (les chiffres du rapport).
Usage : "$PY" -m approaches.a4_filtre.diagnose
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits

from approaches.a4_filtre.src.evaluate import oos_mask
from approaches.a4_filtre.src.features import FEATURES, signal_frame
from approaches.a4_filtre.src.labels import barrier_sigma, labels_frame
from approaches.a4_filtre.src.meta import (
    MODEL_PARAMS, select_and_size, walk_forward_predict, weights_from_selection,
)
from approaches.a4_filtre.src.panel import (
    eligibility, exclude_last_bar, load_panel, pivot, truncate_dev,
)

HERE = Path(__file__).resolve().parent
HORIZON = 14
K_BARRIER = 1.5
LOOKBACK = 30
THRESHOLD = 0.55
SUBPERIODS = [
    ("2020-09-14", "2022-06-01"),
    ("2022-06-01", "2024-06-01"),
    ("2024-06-01", "2026-05-31"),
]


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if p.size == 0 or y.min() == y.max():
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1, dtype=float)
    # rangs moyens pour les ex aequo
    s = pd.Series(p).rank(method="average").to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((s[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _dd_episodes(eq: pd.Series, top: int = 5) -> list[dict]:
    peak = eq.cummax()
    dd = eq / peak - 1.0
    out = []
    in_dd = dd < -1e-9
    # segmenter les episodes (du pic a la recuperation)
    i = 0
    idx = dd.index
    n = len(eq)
    while i < n:
        if not in_dd.iloc[i]:
            i += 1
            continue
        peak_i = i - 1 if i > 0 else 0
        j = i
        while j < n and in_dd.iloc[j]:
            j += 1
        trough = dd.iloc[i:j].idxmin()
        out.append({
            "peak_date": str(pd.Timestamp(idx[peak_i]).date()),
            "trough_date": str(pd.Timestamp(trough).date()),
            "recovery_date": str(pd.Timestamp(idx[j]).date()) if j < n else None,
            "depth": float(-dd.loc[trough]),
            "days": int((idx[j - 1] - idx[peak_i]).days) if j - 1 >= peak_i else 0,
        })
        i = j
    out.sort(key=lambda d: -d["depth"])
    return out[:top]


def main() -> int:
    panel = load_panel()
    panel, _ = exclude_last_bar(panel)
    panel = truncate_dev(panel)
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(panel["ts"], utc=True).unique()))
    closes = pivot(panel, "close")
    highs = pivot(panel, "high")
    lows = pivot(panel, "low")
    qv = pivot(panel, "quote_volume")
    tbq = pivot(panel, "taker_buy_quote")
    funding = pivot(panel, "funding", agg="sum")
    elig = eligibility(panel)

    sig = signal_frame(closes, qv, tbq, funding, elig, lookback_signal=LOOKBACK)
    sig["date_idx"] = sig["date_idx"].astype(int)
    side_wide = pd.DataFrame(np.sign((closes / closes.shift(LOOKBACK) - 1.0).to_numpy()),
                             index=closes.index, columns=closes.columns).fillna(0.0)
    sigma = barrier_sigma(closes.pct_change(), 20, HORIZON)
    lab = labels_frame(closes, highs, lows, side_wide, sigma, horizon=HORIZON, k=K_BARRIER)
    mi = pd.MultiIndex.from_arrays([sig["ts"], sig["symbol"]])
    sig["label"] = lab.stack().reindex(mi).to_numpy()

    n = len(dates)
    splits = list(purged_splits(n, 365, 90, 7))
    prob = walk_forward_predict(sig, splits, horizon=HORIZON, params=MODEL_PARAMS)
    mask = oos_mask(n)
    mask_s = pd.Series(mask, index=dates)

    # --- labels ---
    lab_y = sig["label"].dropna()
    lab_by_year = lab_y.groupby(pd.to_datetime(sig.loc[lab_y.index, "ts"]).dt.year).mean()

    # --- OOS evaluation (v0) ---
    sel = select_and_size(sig, prob, THRESHOLD)
    w0 = weights_from_selection(sel, dates, closes.columns)
    res1 = run_panel_backtest(w0, closes, CostModel(5.0, 1.0), funding_daily=funding, n_trials=2)
    r1 = res1["returns"]
    m1 = summarize_metrics(r1[mask], weights=w0[mask], n_trials=2)
    res2 = run_panel_backtest(w0, closes, CostModel(10.0, 2.0), funding_daily=funding, n_trials=2)
    m2 = summarize_metrics(res2["returns"][mask], n_trials=2)

    w_oos = w0.loc[dates[mask]]
    abs_w = w_oos.abs()
    n_names = (abs_w > 1e-12).sum(axis=1)
    inv = n_names > 0
    maxw = abs_w.max(axis=1)
    hhi = (abs_w ** 2).sum(axis=1)

    # --- attribution par decile de p (OOS, signaux) ---
    oos_sig = sig[(sig["date_idx"] >= 0)].copy()
    oos_sig["in_oos"] = mask[oos_sig["date_idx"].to_numpy()]
    oos_sig["prob"] = prob.reindex(oos_sig.index).to_numpy()
    osig = oos_sig[oos_sig["in_oos"] & oos_sig["prob"].notna()].copy()
    osig["dec"] = pd.qcut(osig["prob"], 10, labels=False, duplicates="drop")
    dec = osig.groupby("dec").agg(p_mean=("prob", "mean"), win=("label", "mean"), n=("label", "size"))

    # --- forward return of selected signals ---
    fwd_ret = (closes.pct_change().shift(-1))
    # (approximation : rendement 1 jour du signal, pour attribution rapide)
    cov = prob.dropna()
    y_oos = sig.loc[cov.index, "label"]
    y_oos = pd.to_numeric(y_oos, errors="coerce")
    auc = _auc(cov.to_numpy(), y_oos.to_numpy())

    # --- sous-periodes ---
    def _sharpe_between(w: pd.DataFrame, a: str, b: str) -> dict:
        res = run_panel_backtest(w, closes, CostModel(5.0, 1.0), funding_daily=funding)
        r = res["returns"]
        seg = r[(r.index >= pd.Timestamp(a, tz="UTC")) & (r.index < pd.Timestamp(b, tz="UTC"))]
        mm = summarize_metrics(seg, n_trials=1)
        return {"sharpe": mm["sharpe"], "t": mm["t_stat"], "total_return": mm["total_return"],
                "max_dd": mm["max_drawdown"], "n": mm["n_periods"]}

    tsmom_w = (np.sign(closes / closes.shift(LOOKBACK) - 1.0)).fillna(0.0)
    tsmom_w = tsmom_w.where(elig.reindex_like(tsmom_w).fillna(False), 0.0)
    den = tsmom_w.abs().sum(axis=1).replace(0.0, np.nan)
    tsmom_w = tsmom_w.div(den, axis=0).fillna(0.0)

    sub = {}
    for a, b in SUBPERIODS:
        sub[f"{a}->{b}"] = {
            "a4_e01": _sharpe_between(w0, a, b),
            "tsmom_30": _sharpe_between(tsmom_w, a, b),
        }

    # --- DD episodes ---
    eq = res1["equity"]
    dd_ep = _dd_episodes(eq[mask], top=5)
    peak = eq[mask].cummax()
    dd = eq[mask] / peak - 1.0

    # --- turnover decomposition ---
    dw = w0.diff().abs()
    dw.iloc[0] = w0.iloc[0]
    turn = dw.sum(axis=1)[mask]
    gross_trade = dw.sum(axis=1)[mask]
    # contribution : part du turnover lie aux changements de signe / entree-sortie
    sign_prev = np.sign(w0.shift(1).fillna(0.0))[mask]
    sign_cur = np.sign(w0)[mask]
    flip = ((sign_prev != 0) & (sign_cur != 0) & (sign_prev != sign_cur)).sum(axis=1)
    ent = ((sign_prev == 0) & (sign_cur != 0)).sum(axis=1)
    sor = ((sign_prev != 0) & (sign_cur == 0)).sum(axis=1)

    out = {
        "dates": {"n": int(n), "first": str(dates[0].date()), "last": str(dates[-1].date()),
                  "n_oos": int(mask.sum()), "oos_first": str(dates[mask][0].date()),
                  "oos_last": str(dates[mask][-1].date())},
        "eligibility": {"mean_names": float(elig.sum(axis=1).mean()),
                        "min": int(elig.sum(axis=1).min()), "max": int(elig.sum(axis=1).max())},
        "labels": {"n_labeled": int(len(lab_y)), "pos_rate": float(lab_y.mean()),
                   "pos_rate_by_year": {str(k): float(v) for k, v in lab_by_year.items()}},
        "v0_metrics": {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in m1.items()},
        "v0_metrics_x2": {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in m2.items()},
        "book": {
            "days_invested_frac": float(inv.mean()),
            "n_names_mean_invested": float(n_names[inv].mean()),
            "n_names_median": float(n_names[inv].median()),
            "n_names_p10": float(n_names[inv].quantile(0.10)),
            "n_names_p90": float(n_names[inv].quantile(0.90)),
            "n_names_min": int(n_names[inv].min()),
            "n_names_max": int(n_names[inv].max()),
            "maxw_mean": float(maxw[inv].mean()), "maxw_median": float(maxw[inv].median()),
            "maxw_p90": float(maxw[inv].quantile(0.90)),
            "hhi_mean": float(hhi[inv].mean()),
            "frac_days_single_name": float((n_names[inv] == 1).mean()),
            "frac_days_le2": float((n_names[inv] <= 2).mean()),
            "frac_days_le5": float((n_names[inv] <= 5).mean()),
        },
        "turnover_detail": {
            "mean_daily": float(turn.mean()),
            "mean_entries": float(ent.mean()), "mean_exits": float(sor.mean()),
            "mean_sign_flips": float(flip.mean()),
        },
        "calibration": {
            "auc_oos": float(auc),
            "win_rate_all_oos": float(osig["label"].mean()),
            "win_rate_selected": float(osig.loc[osig["prob"] > THRESHOLD, "label"].mean()),
            "mean_prob_selected": float(osig.loc[osig["prob"] > THRESHOLD, "prob"].mean()),
            "n_selected_signals": int((osig["prob"] > THRESHOLD).sum()),
            "deciles": {str(k): {"p_mean": float(v["p_mean"]), "win": float(v["win"]), "n": int(v["n"])}
                        for k, v in dec.iterrows()},
        },
        "subperiods": sub,
        "dd_episodes": dd_ep,
        "dd_max": float(dd.min() * -1.0),
        "worst_days": {str(pd.Timestamp(i).date()): float(v) for i, v in r1[mask].nsmallest(10).items()},
        "top_drawdown_contrib": {
            "side_split_invested": {
                "long_frac": float((w_oos > 0).sum().sum() / max(1, (abs_w > 1e-12).sum().sum())),
            },
        },
    }
    out_path = HERE / "diagnostics.json"
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
