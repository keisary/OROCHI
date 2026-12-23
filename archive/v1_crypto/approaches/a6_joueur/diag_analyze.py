"""Analyse diagnostic des poids A6-E01 (v0) : decomposition, sous-periodes, concentration,
expositions aux features, dispersion inter-seeds, simulations post-hoc d'overlays.

Usage : PY313 -m approaches.a6_joueur.diag_analyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from approaches.a6_joueur.src import data as D  # noqa: E402
from socle.backtest.costs import CostModel  # noqa: E402
from socle.backtest.metrics import max_drawdown, sharpe, summarize_metrics, t_stat  # noqa: E402

RES = ROOT / "approaches/a6_joueur/results"


def _frame(arr, dates, symbols):
    return pd.DataFrame(arr, index=pd.DatetimeIndex(dates), columns=symbols)


def _eval(weights, closes, funding, n_trials=2, mult=1.0):
    """Backtest poids [T_w,N] (aligne sur closes[:T_w]) ; retourne (metrics, net, gross, fees, fund)."""
    dates = closes.index
    n = len(weights)
    w = pd.DataFrame(weights, index=dates[:n], columns=closes.columns).fillna(0.0)
    w = w.reindex(dates).fillna(0.0)
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w * rets).sum(axis=1)
    dW = w.diff()
    if len(dW):
        dW.iloc[0] = w.iloc[0]
    turn = dW.abs().sum(axis=1)
    fees = turn * (5.0 + 1.0) * mult / 1e4
    fcost = (w * funding.reindex_like(w).fillna(0.0)).sum(axis=1)
    net = (gross - fees - fcost).fillna(0.0)
    m = summarize_metrics(net.iloc[:n], weights=w.iloc[:n], n_trials=n_trials)
    return m, net.iloc[:n], gross.iloc[:n], fees.iloc[:n], fcost.iloc[:n], turn.iloc[:n]


def _project_cap(w, cap, n_iter=8):
    """Projection douce : |w_i|<=cap, somme=0, |w|_1=1 (par ligne, numpy [...,N])."""
    a = np.array(w, dtype=float, copy=True)
    for _ in range(n_iter):
        a = np.clip(a, -cap, cap)
        a = a - a.mean(axis=-1, keepdims=True)
        den = np.abs(a).sum(axis=-1, keepdims=True)
        a = np.where(den > 1e-9, a / np.maximum(den, 1e-9), 0.0)
    return a


def _smooth(w, kappa):
    out = np.zeros_like(w)
    prev = np.zeros(w.shape[1])
    for t in range(w.shape[0]):
        prev = prev + kappa * (w[t] - prev)
        out[t] = prev
    return out


def _vol_target(unlev_weights, closes, target_ann, lookback=30, cap=2.0, floor=0.1):
    """Scale causal : sigma estimee sur les rendements REALISES passes de la strategie non
    levier. Retourne poids scales [T,N]."""
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    w = np.asarray(unlev_weights, dtype=float)
    T = len(w)
    rets = rets[:T]
    r = (w * rets).sum(axis=1)
    lev = np.ones(T)
    sig = np.nan
    for t in range(T):
        if t >= 20:
            lo = max(0, t - lookback)
            s = r[lo:t].std(ddof=1) * np.sqrt(365.0)
            if np.isfinite(s) and s > 1e-6:
                sig = s
        if np.isfinite(sig):
            lev[t] = float(np.clip(target_ann / sig, floor, cap))
    return w * lev[:, None], lev


def main():
    npz_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (RES / "diag_e01.npz")
    out_path = RES / (npz_path.stem.replace("diag_", "diag_") + "_analysis.json")
    npz = np.load(npz_path, allow_pickle=True)
    weights = npz["weights"].astype(np.float64)
    covered = npz["covered"].astype(bool)
    seed_weights = npz["seed_weights"]
    dates = [str(x) for x in npz["dates"]]
    symbols = [str(x) for x in npz["symbols"]]

    panel = D.load_panel()
    ds = D.build_dataset(panel)
    assert list(ds.symbols) == symbols and [str(d.date()) for d in ds.dates] == dates
    closes_all = pd.DataFrame(ds.closes, index=pd.DatetimeIndex(ds.dates), columns=ds.symbols)
    funding_all = pd.DataFrame(ds.funding, index=pd.DatetimeIndex(ds.dates), columns=ds.symbols)

    eval_idx = np.where(covered)[0]
    eval_idx = eval_idx[eval_idx < len(ds.dates) - 1]
    lo, hi = int(eval_idx.min()), int(eval_idx.max())
    closes = closes_all.iloc[lo:hi + 2]
    funding = funding_all.iloc[lo:hi + 1]
    w_eval = weights[lo:hi + 1]

    out = {}
    m1, net, gross, fees, fcost, turn = _eval(w_eval, closes, funding, n_trials=2, mult=1.0)
    m2, *_ = _eval(w_eval, closes, funding, n_trials=2, mult=2.0)
    dates_eval = closes.index[:hi - lo + 1]
    out["summary"] = {
        "n_periods": int(m1["n_periods"]), "sharpe": m1["sharpe"], "t": m1["t_stat"], "dsr": m1["dsr"],
        "max_dd": m1["max_drawdown"], "total_return": m1["total_return"], "turnover": m1["turnover"],
        "sharpe_x2": m2["sharpe"], "max_dd_x2": m2["max_drawdown"],
        "mean_daily": float(net.mean()), "vol_ann": float(net.std(ddof=1) * np.sqrt(365)),
        "mean_gross_daily": float(gross.mean()), "mean_fees_daily": float(fees.mean()),
        "mean_funding_daily": float(fcost.mean()),
        "sharpe_gross_0cost_0fund": float(sharpe(gross.iloc[:-1])),
        "t_gross": float(t_stat(gross.iloc[:-1])),
        "mean_turnover": float(turn.iloc[:-1].mean()),
    }
    eq = (1 + net.iloc[:-1]).cumprod()
    peak = eq.cummax()
    dd = peak / eq - 1
    imax = int(dd.to_numpy().argmax())
    out["summary"]["maxdd_trough"] = str(dd.index[imax])
    out["summary"]["maxdd_peak"] = str(eq.index[int(np.nanargmax(eq.iloc[:imax + 1].to_numpy()))])

    # --- sous-periodes / annees ---
    r = net.iloc[:-1]
    subperiods = {
        "2020-09-14..2022-06-30": ("2020-09-14", "2022-06-30"),
        "2022-07-01..2024-06-30": ("2022-07-01", "2024-06-30"),
        "2024-07-01..2026-05-30": ("2024-07-01", "2026-05-30"),
    }
    out["subperiods"] = {}
    for name, (a, b) in subperiods.items():
        x = r.loc[a:b]
        eqx = (1 + x).cumprod()
        out["subperiods"][name] = {
            "n": int(len(x)), "sharpe": float(sharpe(x)), "t": float(t_stat(x)),
            "mean_bps": float(x.mean() * 1e4), "vol_ann": float(x.std(ddof=1) * np.sqrt(365)),
            "max_dd": float(max_drawdown(eqx)), "total": float(eqx.iloc[-1] - 1),
        }
    out["yearly"] = {}
    for y in sorted(set(r.index.year)):
        x = r[r.index.year == y]
        out["yearly"][str(y)] = {"n": int(len(x)), "sharpe": float(sharpe(x)),
                                 "mean_bps": float(x.mean() * 1e4), "total": float((1 + x).prod() - 1)}

    # --- concentration / turnover ---
    wv = w_eval[:len(dates_eval)]
    hhi = (wv ** 2).sum(axis=1)
    out["concentration"] = {
        "hhi_mean": float(hhi.mean()), "hhi_p50": float(np.median(hhi)), "hhi_p90": float(np.percentile(hhi, 90)),
        "eff_n_mean": float(1.0 / hhi.mean()),
        "max_abs_w_mean": float(np.abs(wv).max(axis=1).mean()),
        "max_abs_w_p90": float(np.percentile(np.abs(wv).max(axis=1), 90)),
        "max_abs_w_max": float(np.abs(wv).max()),
        "n_long_mean": float(((wv > 1e-4)).sum(axis=1).mean()),
        "n_short_mean": float(((wv < -1e-4)).sum(axis=1).mean()),
        "gross_long_mean": float(np.clip(wv, 0, None).sum(axis=1).mean()),
        "gross_short_mean": float(np.abs(np.clip(wv, None, 0)).sum(axis=1).mean()),
        "turnover_mean": float(turn.iloc[:-1].mean()),
        "turnover_median": float(turn.iloc[:-1].median()),
    }

    # --- expositions aux features (correlation cross-section moyenne) ---
    feat_names = list(D.FEATURE_NAMES)
    feats = ds.features.astype(np.float64)
    elig = ds.elig
    expo = {}
    for j, name in enumerate(feat_names):
        cs = []
        for t in eval_idx:
            m = elig[t]
            if m.sum() < 8:
                continue
            x = feats[t, m, j]
            y = weights[t, m]
            if x.std() < 1e-9 or y.std() < 1e-9:
                continue
            cs.append(float(np.corrcoef(x, y)[0, 1]))
        expo[name] = {"mean_corr": float(np.mean(cs)), "std": float(np.std(cs))}
    out["feature_exposure_corr"] = expo
    # loadings par regression cross-section (pente sur feature z)
    loadings = np.zeros(len(feat_names))
    cnt = 0
    for t in eval_idx:
        m = elig[t]
        if m.sum() < 8:
            continue
        X = feats[t, m, :]
        y = weights[t, m]
        XtX = X.T @ X + 1e-6 * np.eye(X.shape[1])
        beta = np.linalg.solve(XtX, X.T @ y)
        loadings += beta
        cnt += 1
    out["feature_loadings_reg"] = {n: float(v / max(cnt, 1)) for n, v in zip(feat_names, loadings)}

    # --- dispersion inter-seeds ---
    T = len(dates)
    per_seed = np.zeros((3, T, len(symbols)))
    for k in range(len(seed_weights)):
        arr = seed_weights[k]  # [S, Tk, N]
        if arr is None:
            continue
        # retrouver tes/tee depuis covered
        idx = np.where(covered)[0]
        splits = [idx[i:i + 90] for i in range(0, len(idx), 90)]
        # plus simple : reconstruire depuis ds/PROTO
        from socle.backtest.walkforward import purged_splits
        sp = list(purged_splits(T, D.PROTO["train"], D.PROTO["test"], D.PROTO["embargo"]))
        trs, tre, tes, tee = sp[k]
        for s in range(3):
            per_seed[s, tes:tee] = arr[s]
    seed_stats = {}
    for s in range(3):
        ms, *_ = _eval(per_seed[s, lo:hi + 1], closes, funding, n_trials=2)
        seed_stats[f"seed{s}"] = {"sharpe": ms["sharpe"], "t": ms["t_stat"], "max_dd": ms["max_drawdown"],
                                  "turnover": ms["turnover"], "total": ms["total_return"]}
    out["seed_dispersion"] = seed_stats

    # --- simulations post-hoc d'overlays (diagnostic exploratoire sur poids E01) ---
    def sim(tag, w_mod):
        m1_, *_ = _eval(w_mod, closes, funding, n_trials=2, mult=1.0)
        m2_, *_ = _eval(w_mod, closes, funding, n_trials=2, mult=2.0)
        rec = {"tag": tag, "sharpe": m1_["sharpe"], "t": m1_["t_stat"], "max_dd": m1_["max_drawdown"],
               "x2": m2_["sharpe"], "turnover": m1_["turnover"], "total": m1_["total_return"]}
        print(f"{tag:42s} Sharpe {rec['sharpe']:6.3f} t {rec['t']:5.2f} DD {rec['max_dd']:.3f} "
              f"x2 {rec['x2']:6.3f} turn {rec['turnover']:.3f} tot {rec['total']:7.2f}")
        return rec

    sims = [sim("E01 brut", w_eval)]
    for kappa in (0.1, 0.2, 0.3, 0.5):
        sims.append(sim(f"lissage kappa={kappa}", _smooth(w_eval, kappa)))
    for cap in (0.04, 0.06, 0.08, 0.12):
        sims.append(sim(f"cap |w|<={cap}", _project_cap(w_eval, cap)))
    for tv in (0.15, 0.20, 0.25, 0.30):
        wv_, _ = _vol_target(w_eval, closes, tv)
        sims.append(sim(f"vol target {int(tv*100)}%", wv_))
    for kappa in (0.2, 0.3):
        for cap in (0.06, 0.08):
            wm = _project_cap(_smooth(w_eval, kappa), cap)
            sims.append(sim(f"lissage {kappa}+cap {cap}", wm))
            wvt, _ = _vol_target(wm, closes, 0.20)
            sims.append(sim(f"lissage {kappa}+cap {cap}+VT20", wvt))
    out["overlay_sims"] = sims

    out_path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "overlay_sims"}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
