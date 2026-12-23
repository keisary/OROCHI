"""Diagnostic overlays de risque sur un composite momentum cross-sectionnel (features v2).

But : mesurer ce que valent vol targeting, cap, lissage, ponderation 1/vol, controle de DD
sur un signal simple robuste (momentum 30/60/90) avant de les integrer au PPO.
Diagnostic 'donnees/risque' uniquement (pas un essai PPO, pas compte dans trials.jsonl).

Usage : PY313 -m approaches.a6_joueur.overlay_scan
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
from socle.backtest.walkforward import purged_splits  # noqa: E402

RES = ROOT / "approaches/a6_joueur/results"


def _norm_rows(s):
    s = s - s.mean(axis=1, keepdims=True)
    den = np.abs(s).sum(axis=1, keepdims=True)
    return np.where(den > 1e-12, s / np.maximum(den, 1e-12), 0.0)


def _eval(w, ret, fund, dates, mult=1.0):
    gross = (w * ret).sum(axis=1)
    dw = np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1])))
    turn = np.abs(dw).sum(axis=1)
    fees = turn * 6.0 * mult / 1e4
    net = gross - fees - (w * fund).sum(axis=1)
    eq = np.cumprod(1 + net)
    return {"sharpe": float(sharpe(net)), "t": float(t_stat(net)), "dd": float(max_drawdown(eq)),
            "turn": float(turn.mean()), "tot": float(eq[-1] - 1)}, net


def _summ(tag, w, ret, fund, dates, out):
    m1, net = _eval(w, ret, fund, dates, 1.0)
    m2, _ = _eval(w, ret, fund, dates, 2.0)
    s = []
    for a, b in (("2020-09-14", "2022-06-30"), ("2022-07-01", "2024-06-30"), ("2024-07-01", "2026-05-30")):
        x = pd.Series(net, index=dates).loc[a:b].to_numpy()
        s.append(float(sharpe(x)))
    rec = {"tag": tag, **{k: round(v, 4) for k, v in m1.items()}, "x2": round(m2["sharpe"], 4),
           "s1": round(s[0], 3), "s2": round(s[1], 3), "s3": round(s[2], 3)}
    out.append(rec)
    print(f"{tag:34s} Sharpe {m1['sharpe']:6.3f} t {m1['t']:5.2f} DD {m1['dd']:.3f} x2 {m2['sharpe']:6.3f} "
          f"turn {m1['turn']:.3f} sub {np.round(s, 2)}")
    return rec


def _smooth(w, kappa):
    out = np.zeros_like(w)
    prev = np.zeros(w.shape[1])
    for t in range(w.shape[0]):
        prev = prev + kappa * (w[t] - prev)
        out[t] = prev
    return out


def _cap(w, cap, it=8):
    a = np.array(w, copy=True)
    for _ in range(it):
        a = np.clip(a, -cap, cap)
        a = a - a.mean(axis=1, keepdims=True)
        den = np.abs(a).sum(axis=1, keepdims=True)
        a = np.where(den > 1e-12, a / np.maximum(den, 1e-12), 0.0)
    return a


def _vol_target(w, ret, target, lookback=30, cap=2.0, floor=0.2, basis="strategy"):
    T = len(w)
    if basis == "strategy":
        r = (w * ret).sum(axis=1)
    else:
        raise ValueError(basis)
    lev = np.ones(T)
    sig = np.nan
    for t in range(T):
        if t >= 20:
            s = r[max(0, t - lookback):t].std(ddof=1) * np.sqrt(365.0)
            if np.isfinite(s) and s > 1e-6:
                sig = s
        if np.isfinite(sig):
            lev[t] = float(np.clip(target / sig, floor, cap))
    return w * lev[:, None], lev


def _dd_throttle(w, ret, soft=0.15, hard=0.25):
    """Reduit l'exposition quand le DD cumule de la strategie depasse soft/hard."""
    T = len(w)
    r = (w * ret).sum(axis=1)
    lev = np.ones(T)
    eq = 1.0
    peak = 1.0
    for t in range(T):
        dd = 1.0 - eq / peak
        l = 1.0 if dd < soft else (0.5 if dd < hard else 0.25)
        lev[t] = l
        r_t = r[t] * l
        eq *= (1 + r_t)
        peak = max(peak, eq)
    return w * lev[:, None], lev


def main():
    panel = D.load_panel()
    ds = D.build_dataset(panel, feature_set="v2")
    T = len(ds.dates)
    cov = np.zeros(T, bool)
    for _trs, _tre, tes, tee in purged_splits(T, D.PROTO["train"], D.PROTO["test"], D.PROTO["embargo"]):
        cov[tes:tee] = True
    idx = np.where(cov)[0]
    idx = idx[idx < T - 1]
    lo, hi = int(idx.min()), int(idx.max())
    dates = pd.DatetimeIndex(ds.dates[lo:hi + 1])
    ret = ds.ret_next[lo:hi + 1].astype(np.float64)
    fund = ds.funding[lo:hi + 1].astype(np.float64)
    elig = ds.elig[lo:hi + 1]
    feats = ds.features[lo:hi + 1].astype(np.float64)
    N = feats.shape[1]
    idx30 = ds.feature_names.index("ret30")
    idx60 = ds.feature_names.index("ret60")
    idx90 = ds.feature_names.index("ret90")
    ivol = ds.feature_names.index("vol30")

    score = feats[:, :, idx30] + feats[:, :, idx60] + feats[:, :, idx90]
    score = np.where(elig, score, 0.0)
    w_mom = _norm_rows(score)

    out = []
    print("== momentum 30/60/90 composite ==")
    _summ("mom_base", w_mom, ret, fund, dates, out)
    _summ("mom_smooth0.5", _smooth(w_mom, 0.5), ret, fund, dates, out)
    _summ("mom_smooth0.3", _smooth(w_mom, 0.3), ret, fund, dates, out)
    _summ("mom_cap0.05", _cap(w_mom, 0.05), ret, fund, dates, out)
    _summ("mom_smooth0.3_cap0.05", _cap(_smooth(w_mom, 0.3), 0.05), ret, fund, dates, out)

    # ponderation 1/vol : score / vol30 (vol30 = log vol, exp pour revenir a l'echelle)
    vol_scale = np.exp(-feats[:, :, ivol])  # 1/vol
    vol_scale = np.clip(vol_scale / np.median(vol_scale[np.isfinite(vol_scale)]), 0.2, 5.0)
    w_mom_v = _norm_rows(score * vol_scale)
    _summ("mom_invvol_base", w_mom_v, ret, fund, dates, out)
    _summ("mom_invvol_smooth0.3", _smooth(w_mom_v, 0.3), ret, fund, dates, out)
    _summ("mom_invvol_cap0.05", _cap(w_mom_v, 0.05), ret, fund, dates, out)

    for base_tag, wb in (("mom", w_mom), ("mom_invvol", w_mom_v)):
        for tv in (0.10, 0.15, 0.20, 0.25):
            wvt, _ = _vol_target(wb, ret, tv)
            _summ(f"{base_tag}_VT{int(tv*100)}", wvt, ret, fund, dates, out)
        for soft, hard in ((0.10, 0.20), (0.15, 0.25), (0.20, 0.30)):
            wdd, _ = _dd_throttle(wb, ret, soft, hard)
            _summ(f"{base_tag}_DDctl{int(soft*100)}_{int(hard*100)}", wdd, ret, fund, dates, out)

    # combine : invvol + smooth + cap + VT + dd throttle
    wb = _cap(_smooth(w_mom_v, 0.3), 0.04)
    _summ("combo_prep", wb, ret, fund, dates, out)
    for tv in (0.12, 0.15, 0.18, 0.22):
        wvt, _ = _vol_target(wb, ret, tv)
        _summ(f"combo_VT{int(tv*100)}", wvt, ret, fund, dates, out)

    # market-vol scaling (BTC 30j vol) : scale = clip(0.5 / btcvol, .3, 1.5)
    btc = ds.features[:, :, 0]  # placeholder
    btc_ret = ds.ret_next[:, [ds.symbols.index("BTCUSDT")]].reshape(-1)[:T] if "BTCUSDT" in ds.symbols else None
    if btc_ret is not None:
        b = pd.Series(btc_ret, index=ds.dates)
        bv = b.rolling(20, min_periods=20).std() * np.sqrt(365)
        target = 0.60
        lev = (target / bv).clip(0.3, 1.5).fillna(1.0).to_numpy()[lo:hi + 1]
        _summ("mom_btcvolscale", w_mom * lev[:, None], ret, fund, dates, out)
        _summ("mom_invvol_btcvolscale", w_mom_v * lev[:, None], ret, fund, dates, out)

    (RES / "overlay_scan.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
