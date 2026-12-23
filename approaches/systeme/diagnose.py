"""Diagnostics post-évaluation (pas de nouveaux essais) : décomposition coûts/funding,
convention de funding économique f_{t+1}, persistance des régimes, PBO des variantes.

Usage : "$PY" -m approaches.systeme.diagnose
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import deflated_sharpe_ratio, pbo_cscv, sharpe, summarize_metrics
from socle.backtest.walkforward import purged_splits

from approaches.systeme.src.data import load_dev
from approaches.systeme.src.evaluate import BASE_COST, V0_TRIALS, oos_mask
from approaches.systeme.src.regime import build_regime_features, fold_regime_models
from approaches.systeme.src.system import build_system_weights

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "trials_results.json"
OUT = HERE / "results" / "diagnostics.json"


def _decomp(w, closes, funding, mask):
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w * rets).sum(axis=1)
    dW = w.diff()
    dW.iloc[0] = w.iloc[0]
    fees = BASE_COST.trade_cost(dW.abs().sum(axis=1))
    fc = (w * funding.reindex_like(w).fillna(0.0)).sum(axis=1) if funding is not None else 0.0 * gross
    return {
        "gross_bps_day": round(float(gross[mask].mean() * 1e4), 3),
        "fees_bps_day": round(float(-fees[mask].mean() * 1e4), 3),
        "funding_bps_day": round(float(-fc[mask].mean() * 1e4), 3),
        "net_bps_day": round(float((gross - fees - fc)[mask].mean() * 1e4), 3),
    }


def main() -> int:
    res = json.loads(RESULTS.read_text(encoding="utf-8"))["results"]
    data = load_dev()
    dates, closes, funding = data["dates"], data["close"], data["funding"]
    mask = oos_mask(len(dates))
    n_trials = len(res)
    cache: dict = {}
    out: dict = {"n_trials": n_trials, "n_trials_cum": V0_TRIALS + n_trials, "candidates": {}, "pbo": {}}

    # 1) décomposition + convention de funding économique
    for tid in ["SYS-E03", "SYS-E29", "SYS-E32", "SYS-E35"]:
        cfg = res[tid]["config"]
        w, info = build_system_weights(data, cfg, seed=42, cache=cache)
        d = _decomp(w, closes, funding, mask)
        r_econ = run_panel_backtest(w, closes, BASE_COST, funding_daily=funding.shift(-1), n_trials=n_trials)
        r_econ2 = run_panel_backtest(w, closes, BASE_COST.scaled(2.0), funding_daily=funding.shift(-1), n_trials=n_trials)
        m_econ = summarize_metrics(r_econ["returns"][mask], weights=w[mask], n_trials=n_trials)
        m_econ2 = summarize_metrics(r_econ2["returns"][mask], weights=w[mask], n_trials=n_trials)
        out["candidates"][tid] = {
            "decomposition": d,
            "funding_f_next": {"sharpe": round(float(m_econ["sharpe"]), 4),
                               "t": round(float(m_econ["t_stat"]), 3),
                               "max_dd": round(float(m_econ["max_drawdown"]), 4),
                               "sharpe_x2": round(float(m_econ2["sharpe"]), 4)},
            "overlay_diag": info.get("overlay_diag"),
        }

    # 2) diagnostics des régimes (HMM 2 états et seuils 4 états), OOS
    obs, trend, mvol = build_regime_features(data)
    splits = list(purged_splits(len(dates), 365, 90, 7))
    for name, kind, ns in [("hmm2", "hmm", 2), ("thresh4", "threshold", 4)]:
        folds = fold_regime_models(obs, trend, mvol, splits, kind=kind, n_states=ns,
                                   seed=42, thresh_mode="rolling")
        probs = np.full((len(dates), ns), np.nan)
        for f in folds:
            probs[f["tr_e"]:f["te_e"]] = f["live_probs"]
        dm = dates[mask]
        p = probs[mask]
        rec = {"state_fracs_oos": [round(float(x), 3) for x in p.mean(axis=0)],
               "switch_rate_per_day": round(float((p.argmax(1)[1:] != p.argmax(1)[:-1]).mean()), 4)}
        if kind == "hmm":
            A = np.mean([f["params"]["A"] for f in folds], axis=0)
            rec["mean_A"] = [[round(float(x), 4) for x in row] for row in A]
            rec["mean_dwell_days"] = [round(float(1.0 / max(1e-6, 1.0 - A[k, k])), 1) for k in range(ns)]
            # prévision de vol future : corrélation p(high) avec vol réalisée des 20 j suivants
            rets = data["rets"]
            mvol_fwd = pd.Series(data["mret"]).rolling(20).std().shift(-20) * np.sqrt(365.0)
            rec["corr_p_high_vs_fwd_vol20"] = round(float(
                pd.Series(p[:, 1], index=dm).corr(mvol_fwd.reindex(dates)[mask])), 3)
            rec["corr_p_high_vs_current_vol"] = round(float(
                pd.Series(p[:, 1], index=dm).corr(pd.Series(mvol, index=dates)[mask])), 3)
        else:
            # stress = état 2 (high vol & down), euphorie = 3 (high vol & up)
            mvol_fwd = pd.Series(data["mret"]).rolling(20).std().shift(-20) * np.sqrt(365.0)
            for k in range(ns):
                rec[f"corr_state{k}_fwd_vol"] = round(float(
                    pd.Series(p[:, k], index=dm).corr(mvol_fwd.reindex(dates)[mask])), 3)
        out.setdefault("regimes", {})[name] = rec

    # 3) PBO CSCV sur les variantes statiques M/C/carry (même famille, OOS)
    fam = ["SYS-E03", "SYS-E05", "SYS-E07", "SYS-E14", "SYS-E15", "SYS-E16", "SYS-E17", "SYS-E18",
           "SYS-E19", "SYS-E20", "SYS-E29", "SYS-E30", "SYS-E31", "SYS-E32", "SYS-E33", "SYS-E34", "SYS-E36"]
    cols = []
    for tid in fam:
        if tid not in res:
            continue
        w, _ = build_system_weights(data, res[tid]["config"], seed=42, cache=cache)
        r = run_panel_backtest(w, closes, BASE_COST, funding_daily=funding, n_trials=n_trials)["returns"][mask]
        cols.append(r.to_numpy())
    mat = np.column_stack(cols)
    out["pbo"] = {"family": "statiques carry/MC + overlay", "n_configs": int(mat.shape[1]),
                  "pbo_cscv": round(float(pbo_cscv(mat, n_splits=10)), 3)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
