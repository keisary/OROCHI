"""Scan des signaux elementaires sur les features v2 (diagnostic 'donnees', pas un essai PPO).

Pour chaque feature : portefeuille cross-sectionnel dollar-neutre |w|1=1 (w ~ signe * z_t,
normalise chaque jour), evalue en OOS walk-forward (memes dates que le juge : 2020-09-14 ->
2026-05-30, couts 6 bps + funding, stress x2), avec sous-periodes.

Usage : PY313 -m approaches.a6_joueur.signal_scan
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
from socle.backtest.metrics import max_drawdown, sharpe, t_stat  # noqa: E402

RES = ROOT / "approaches/a6_joueur/results"

# signe economique attendu (a priori) : +1 = long haut, -1 = long bas
PRIOR_SIGN = {
    "ret1": -1, "ret3": -1, "ret7": 1, "ret14": 1, "ret30": 1, "ret60": 1, "ret90": 1,
    "vol7": -1, "vol30": -1, "volratio": -1, "range": -1, "taker": 1, "log_trades": 1,
    "log_qv": 1, "qv_rel30": 1, "funding": -1, "fund_mean7": -1, "fund_mean30": -1,
    "age": 0, "beta_btc": -1,
}


def _weights_from_score(score: np.ndarray) -> np.ndarray:
    s = score - score.mean()
    den = np.abs(s).sum()
    return s / den if den > 1e-12 else np.zeros_like(s)


def _eval(w: np.ndarray, ret_next: np.ndarray, funding: np.ndarray, dates: pd.DatetimeIndex,
          mult: float = 1.0) -> dict:
    """w, ret_next, funding : [n, N] alignes (w_t -> ret_next_t)."""
    gross = (w * ret_next).sum(axis=1)
    dw = np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1])))
    turn = np.abs(dw).sum(axis=1)
    fees = turn * 6.0 * mult / 1e4
    fcost = (w * funding).sum(axis=1)
    net = gross - fees - fcost
    eq = np.cumprod(1.0 + net)
    out = {"sharpe": float(sharpe(net)), "t": float(t_stat(net)), "max_dd": float(max_drawdown(eq)),
           "turnover": float(turn.mean()), "total": float(eq[-1] - 1), "mean_bps": float(net.mean() * 1e4)}
    return out, net


def main():
    panel = D.load_panel()
    ds = D.build_dataset(panel, feature_set="v2")
    T = len(ds.dates)
    from socle.backtest.walkforward import purged_splits
    cov = np.zeros(T, bool)
    for _trs, _tre, tes, tee in purged_splits(T, D.PROTO["train"], D.PROTO["test"], D.PROTO["embargo"]):
        cov[tes:tee] = True
    idx = np.where(cov)[0]
    idx = idx[idx < T - 1]
    lo, hi = int(idx.min()), int(idx.max())
    n = hi - lo + 1
    dates = pd.DatetimeIndex(ds.dates[lo:hi + 1])
    ret = ds.ret_next[lo:hi + 1]
    fund = ds.funding[lo:hi + 1]
    elig = ds.elig[lo:hi + 1]
    feats = ds.features[lo:hi + 1].astype(np.float64)

    def sub(net, a, b):
        x = pd.Series(net, index=dates).loc[a:b].to_numpy()
        eq = np.cumprod(1 + x)
        return float(sharpe(x)), float(max_drawdown(eq))

    rows = []
    for j, name in enumerate(ds.feature_names):
        for sign in (1, -1):
            w = np.zeros_like(feats[:, :, 0])
            for t in range(n):
                m = elig[t]
                if m.sum() >= 8:
                    w[t, m] = _weights_from_score(feats[t, m, j])
            w = w * sign
            m1, net = _eval(w, ret, fund, dates, 1.0)
            m2, _ = _eval(w, ret, fund, dates, 2.0)
            s1, _ = sub(net, "2020-09-14", "2022-06-30")
            s2, _ = sub(net, "2022-07-01", "2024-06-30")
            s3, _ = sub(net, "2024-07-01", "2026-05-30")
            rows.append({"feature": name, "sign": sign, "prior": int(PRIOR_SIGN.get(name, 0)),
                         **m1, "x2": m2["sharpe"], "s1": s1, "s2": s2, "s3": s3})
    df = pd.DataFrame(rows)
    df["n_pos"] = (df[["s1", "s2", "s3"]] > 0).sum(axis=1)
    df = df.sort_values("sharpe", ascending=False)
    df.to_json(RES / "signal_scan.json", orient="records", indent=1)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))

    # composites a priori (signe economique)
    print("\n== composites (signe a priori) ==")
    for tag, names in {
        "lowvol+carry": ["vol7", "vol30", "funding", "fund_mean7"],
        "carry": ["funding", "fund_mean7", "fund_mean30"],
        "taker": ["taker"],
        "momentum30": ["ret30", "ret60", "ret90"],
        "reversal1": ["ret1"],
        "v0_like": ["vol7", "vol30", "funding", "taker", "ret30", "ret1"],
        "all_prior": list(D.FEATURE_NAMES_V2),
    }.items():
        w = np.zeros_like(feats[:, :, 0])
        for t in range(n):
            m = elig[t]
            if m.sum() < 8:
                continue
            sc = np.zeros(int(m.sum()))
            for nm in names:
                j = ds.feature_names.index(nm)
                sg = PRIOR_SIGN.get(nm, 0)
                if sg != 0:
                    sc += sg * feats[t, m, j]
            w[t, m] = _weights_from_score(sc)
        m1, net = _eval(w, ret, fund, dates, 1.0)
        m2, _ = _eval(w, ret, fund, dates, 2.0)
        s = [sub(net, a, b)[0] for a, b in (("2020-09-14", "2022-06-30"), ("2022-07-01", "2024-06-30"), ("2024-07-01", "2026-05-30"))]
        print(f"{tag:14s} Sharpe {m1['sharpe']:6.3f} t {m1['t']:5.2f} DD {m1['max_dd']:.3f} x2 {m2['sharpe']:6.3f} "
              f"turn {m1['turnover']:.3f} sub {np.round(s, 2)}")


if __name__ == "__main__":
    main()
