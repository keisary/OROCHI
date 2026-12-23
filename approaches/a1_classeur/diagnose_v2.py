"""Diagnostic v0 (A1-E03, MLP h=7, deciles) — ou part le Sharpe ?

N'est PAS un essai supplementaire : decompose une configuration DEJA pre-enregistree
(A1-E03) pour comprendre les trois echecs v0 (turnover 1.10 -> x2 0.468 ; maxDD 0.519 ;
DSR 0.912). Aucune nouvelle configuration OOS n'est evaluee ici.

Sorties : approaches/a1_classeur/diagnostics_v2.json (+ resume console).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a1_classeur.src import pipeline as pl  # noqa: E402
from approaches.a1_classeur.src.portfolio import (CostModel, decile_weights,  # noqa: E402
                                                  evaluate_weights)
from socle.backtest.engine import run_panel_backtest  # noqa: E402
from socle.backtest.metrics import (max_drawdown, sharpe, summarize_metrics,  # noqa: E402
                                    t_stat, turnover)

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
SUBPERIODS = [("s1_2020-09_2022-06", "2020-09-14", "2022-06-30"),
              ("s2_2022-07_2024-06", "2022-07-01", "2024-06-30"),
              ("s3_2024-07_2026-05", "2024-07-01", "2026-05-31")]


def _rank_ic(score_row: np.ndarray, fwd_row: np.ndarray) -> float:
    m = np.isfinite(score_row) & np.isfinite(fwd_row)
    if m.sum() < 5:
        return np.nan
    a = pd.Series(score_row[m]).rank().to_numpy()
    b = pd.Series(fwd_row[m]).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def dd_episodes(ret: pd.Series, top: int = 3) -> list[dict]:
    eq = (1.0 + ret.fillna(0.0)).cumprod()
    peak = eq.cummax()
    dd = 1.0 - eq / peak
    eps = []
    in_dd = False
    start = None
    for i, (ts, v) in enumerate(dd.items()):
        if v > 1e-9 and not in_dd:
            in_dd, start = True, ts
        if in_dd and (v <= 1e-9 or i == len(dd) - 1):
            seg = dd.loc[start:ts]
            eps.append({"peak_date": str(start.date()), "trough_date": str(seg.idxmax().date()),
                        "max_dd": float(seg.max()), "start": str(start.date()),
                        "end": str(ts.date())})
            in_dd = False
    return sorted(eps, key=lambda e: -e["max_dd"])[:top]


def main() -> int:
    cutoff = pl.DEV_CUTOFF
    ds = pl.prepare("D:/OROCHI/data", cutoff=cutoff)
    mask = ds.mask
    closes = ds.closes
    dates = ds.dates

    cache_path = CACHE / "scores_v0_mlp_h7.parquet"
    if cache_path.exists():
        scores = pd.read_parquet(cache_path)
    else:
        scores = pl.scores_for(ds, "mlp", 7)
        CACHE.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(cache_path)

    w = decile_weights(scores, ds.eligible).reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    net_res = run_panel_backtest(w, closes, CostModel(5, 1), funding_daily=ds.funding_w)
    gross_res = run_panel_backtest(w, closes, CostModel(0, 0), funding_daily=None)
    fees_only = run_panel_backtest(w, closes, CostModel(5, 1), funding_daily=None)
    r_net = net_res["returns"][mask]
    r_gross = gross_res["returns"][mask]
    r_fees = fees_only["returns"][mask]
    oos_dates = dates[mask]

    out: dict = {"config": "A1-E03 (v0) MLP h=7 deciles, |w|=1", "cutoff": cutoff,
                 "n_oos": int(mask.sum()), "oos_start": str(oos_dates[0].date()),
                 "oos_end": str(oos_dates[-1].date())}

    # ---- 1. turnover decomposition -----------------------------------------
    wv = w.to_numpy(float)
    prev = np.vstack([np.zeros((1, wv.shape[1])), wv[:-1]])
    dw = np.abs(wv - prev).sum(axis=1)
    entering = np.where(prev == 0.0, np.abs(wv), 0.0).sum(axis=1)
    exiting = np.where(wv == 0.0, np.abs(prev), 0.0).sum(axis=1)
    adjust = np.where((wv != 0.0) & (prev != 0.0), np.abs(wv - prev), 0.0).sum(axis=1)
    m_oos = mask
    out["turnover"] = {
        "total_mean": float(dw[m_oos].mean()),
        "entering_mean": float(entering[m_oos].mean()),
        "exiting_mean": float(exiting[m_oos].mean()),
        "adjust_within_names_mean": float(adjust[m_oos].mean()),
        "share_adjust": float(adjust[m_oos].sum() / max(dw[m_oos].sum(), 1e-12)),
        "share_enter_exit": float((entering[m_oos].sum() + exiting[m_oos].sum()) / max(dw[m_oos].sum(), 1e-12)),
    }
    # overlap of the long leg day over day
    long_w = (wv > 0)
    short_w = (wv < 0)
    ov_l, ov_s, flip = [], [], []
    for i in range(1, len(wv)):
        if not m_oos[i] or not m_oos[i - 1]:
            continue
        nl, ns = long_w[i].sum(), short_w[i].sum()
        if nl == 0 or ns == 0:
            continue
        ov_l.append((long_w[i] & long_w[i - 1]).sum() / nl)
        ov_s.append((short_w[i] & short_w[i - 1]).sum() / ns)
        flip.append(((long_w[i] & short_w[i - 1]) | (short_w[i] & long_w[i - 1])).sum() / max(nl, 1))
    out["legs"] = {"mean_n_long": float(long_w[m_oos].sum(axis=1).mean()),
                   "mean_n_short": float(short_w[m_oos].sum(axis=1).mean()),
                   "max_abs_weight_mean": float(np.abs(wv[m_oos]).max(axis=1).mean()),
                   "long_overlap_day_over_day": float(np.mean(ov_l)),
                   "short_overlap_day_over_day": float(np.mean(ov_s)),
                   "share_long_short_flips": float(np.mean(flip))}

    # ---- 2. drawdowns --------------------------------------------------------
    out["drawdown"] = {"max_dd_net": float(max_drawdown((1 + r_net).cumprod())),
                       "max_dd_gross": float(max_drawdown((1 + r_gross).cumprod())),
                       "episodes_net": dd_episodes(r_net, 4),
                       "episodes_gross": dd_episodes(r_gross, 3)}

    # ---- 3. sub-periodes (critere 3) ----------------------------------------
    sub = {}
    for name, a, b in SUBPERIODS:
        m = (oos_dates >= pd.Timestamp(a, tz="UTC")) & (oos_dates <= pd.Timestamp(b, tz="UTC"))
        sub[name] = {"n": int(m.sum()), "sharpe_net": float(sharpe(r_net[m])),
                     "sharpe_gross": float(sharpe(r_gross[m])), "t_net": float(t_stat(r_net[m])),
                     "mean_net_bps": float(r_net[m].mean() * 1e4),
                     "mean_gross_bps": float(r_gross[m].mean() * 1e4),
                     "max_dd_net": float(max_drawdown((1 + r_net[m]).cumprod()))}
    out["subperiods"] = sub
    yr = r_net.groupby(r_net.index.year).agg(["mean", "std", "count"])
    out["by_year_net"] = {int(k): {"mean_bps": float(v["mean"] * 1e4),
                                   "sharpe": float(v["mean"] / v["std"] * np.sqrt(365)) if v["std"] > 0 else 0.0,
                                   "n": int(v["count"])} for k, v in yr.iterrows()}

    # ---- 4. decomposition frais / funding par annee -------------------------
    fees_s = (r_gross - r_fees)
    fund_s = (r_fees - r_net)
    out["decomposition_bps_day"] = {
        "gross": float(r_gross.mean() * 1e4), "fees": float(fees_s.mean() * 1e4),
        "funding": float(fund_s.mean() * 1e4), "net": float(r_net.mean() * 1e4),
        "vol_ann_net": float(r_net.std() * np.sqrt(365)), "vol_ann_gross": float(r_gross.std() * np.sqrt(365))}

    # ---- 5. funding par jambe ------------------------------------------------
    fw = ds.funding_w.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    lw = w.clip(lower=0.0)
    sw = (-w).clip(lower=0.0)
    ln = lw.sum(axis=1).replace(0.0, np.nan)
    sn = sw.sum(axis=1).replace(0.0, np.nan)
    fund_long = (lw * fw).sum(axis=1) / ln
    fund_short = (sw * fw).sum(axis=1) / sn
    out["funding_legs_bps_day"] = {
        "long_leg_avg_funding_bps": float(fund_long[mask].mean() * 1e4),
        "short_leg_avg_funding_bps": float(fund_short[mask].mean() * 1e4),
        "net_funding_cost_bps_day": float(((w * fw).sum(axis=1))[mask].mean() * 1e4),
        "funding_paid_by_long_share": float((fund_long[mask] > 0).mean()),
    }

    # ---- 6. beta / alpha vs BTC ---------------------------------------------
    rets = closes.pct_change()
    btc = rets["BTCUSDT"] if "BTCUSDT" in rets.columns else rets.mean(axis=1)
    mkt = (rets.where(ds.eligible).mean(axis=1))
    for tag, y in (("net", r_net), ("gross", r_gross)):
        d = pd.DataFrame({"y": y, "btc": btc.reindex(y.index), "mkt": mkt.reindex(y.index)}).dropna()
        X = np.column_stack([np.ones(len(d)), d["btc"].to_numpy(), d["mkt"].to_numpy()])
        coef, *_ = np.linalg.lstsq(X, d["y"].to_numpy(), rcond=None)
        resid = d["y"].to_numpy() - X @ coef
        r2 = 1 - resid.var() / d["y"].var()
        out[f"beta_{tag}"] = {"alpha_bps_day": float(coef[0] * 1e4), "beta_btc": float(coef[1]),
                              "beta_mkt": float(coef[2]), "r2": float(r2),
                              "corr_btc": float(np.corrcoef(d["y"], d["btc"])[0, 1])}

    # ---- 7. IC : par annee et par horizon -----------------------------------
    close = closes
    elig = ds.eligible
    ic = {}
    for h in (1, 3, 5, 7, 14, 30):
        fwd = (close.shift(-h) / close - 1.0).where(elig)
        fwd = fwd.reindex(columns=scores.columns)
        vals = []
        per_year: dict[int, list[float]] = {}
        for ts in scores.index:
            if ts not in fwd.index:
                continue
            s = scores.loc[ts].to_numpy(float)
            f = fwd.loc[ts].to_numpy(float)
            v = _rank_ic(s, f)
            if np.isfinite(v):
                vals.append(v)
                per_year.setdefault(ts.year, []).append(v)
        ic[f"h{h}"] = {"mean_ic": float(np.mean(vals)), "std": float(np.std(vals)),
                       "ir": float(np.mean(vals) / max(np.std(vals), 1e-12)),
                       "n_days": len(vals),
                       "by_year": {int(k): float(np.mean(v)) for k, v in sorted(per_year.items())}}
    out["rank_ic"] = ic

    # ---- 8. persistence du signal --------------------------------------------
    sranks = scores.where(elig).rank(axis=1, pct=True)
    ac1 = sranks.corrwith(sranks.shift(1), axis=1)
    ac5 = sranks.corrwith(sranks.shift(5), axis=1)
    top = (sranks >= 0.9)
    top_ov = (top & top.shift(1)).sum(axis=1) / top.sum(axis=1).replace(0, np.nan)
    out["signal_persistence"] = {"rank_ac1_mean": float(ac1[mask].mean()),
                                 "rank_ac5_mean": float(ac5[mask].mean()),
                                 "top_decile_overlap_day_over_day": float(top_ov[mask].mean())}

    # ---- 9. vol clustering : Sharpe futur par quintile de vol trailee ---------
    rv = r_gross.rolling(20, min_periods=15).std() * np.sqrt(365)
    q = pd.qcut(rv, 5, labels=False, duplicates="drop")
    fut = pd.Series(r_gross.to_numpy(), index=r_gross.index).shift(-20)
    volq = {}
    for k in range(5):
        idx = q[q == k].index
        volq[int(k)] = {"vol_ann_mean": float(rv.loc[idx].mean()),
                        "fwd20_sharpe": float(fut.loc[idx].mean() / max(fut.loc[idx].std(), 1e-12) * np.sqrt(365)) if len(idx) > 5 else None,
                        "fwd20_mean_bps": float(fut.loc[idx].mean() * 1e4)}
    out["vol_quintiles"] = volq

    # ---- 10. what if we had traded a rank-proportional portfolio (diagnostic
    #           of the SAME scores, no new model) -----------------------------
    s = scores.where(elig)
    rp = s.rank(axis=1, pct=True).sub(0.5)
    rp = rp.div(rp.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    rp = rp.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    ev_rp = evaluate_weights(rp, closes, ds.funding_w, mask, n_trials=4, mults=(1.0, 2.0))
    ev_rp.pop("returns_oos", None)
    out["same_scores_rank_weights_diag"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                            for k, v in ev_rp.items()}

    p = HERE / "diagnostics_v2.json"
    p.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str)[:6000])
    print("->", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
