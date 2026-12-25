"""OROCHI v3 — PORTE 2, étude 5 : features de prévisibilité causales (VR Lo-MacKinlay, Hurst, entropie de
permutation) + gating des mécanismes clés par régime.

Fenêtres strictement passées (aucune donnée future). Test Δ futur = 0 dans tests/test_v3_gates.py.
Sorties : data/v3/features_regime.parquet, reports/v3/gate2_gating.json
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import V3_DATA, save_json, stats_block  # noqa: E402
from v3.event_studies.common import (  # noqa: E402
    ccy_prices,
    last_biz_days_of_month,
    load_closes_ends,
    local_utc_times,
    spread_for_ccy,
)
from v3.event_studies.study_itsm import local_hour_wide  # noqa: E402

ASSETS = [
    "USA500.IDX-USD",
    "USATECH.IDX-USD",
    "DEU.IDX-EUR",
    "GBR.IDX-GBP",
    "JPN.IDX-JPY",
    "AUS.IDX-AUD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "AUDUSD",
    "USDCAD",
    "USDCHF",
]


def daily_close(cl: pd.DataFrame, sym: str) -> pd.Series:
    s = cl[sym].dropna()
    d = pd.DatetimeIndex(s.index).normalize()
    s = pd.Series(s.to_numpy(), index=d)
    return s[~s.index.duplicated(keep="last")]


def perm_entropy_window(x: np.ndarray, order: int = 4) -> float:
    w = sliding_window_view(x, order)
    pat = np.argsort(np.argsort(w, axis=1, kind="stable"), axis=1)
    base = order ** np.arange(order - 1, -1, -1)
    codes = pat @ base
    counts = np.bincount(codes, minlength=order**order)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(order)))


def var_ratio(x: np.ndarray, q: int = 5) -> float:
    if len(x) < q + 2:
        return np.nan
    r1 = x.var()
    if not np.isfinite(r1) or r1 <= 0:
        return np.nan
    rs = sliding_window_view(x, q).sum(axis=1)
    return float(rs.var() / (q * r1))


def hurst_vt(x: np.ndarray, qs=(1, 2, 4, 8, 16)) -> float:
    logs = []
    for q in qs:
        s = x if q == 1 else sliding_window_view(x, q).sum(axis=1)
        sd = s.std()
        if not np.isfinite(sd) or sd <= 0:
            return np.nan
        logs.append(np.log(sd))
    return float(np.polyfit(np.log(np.array(qs, dtype=float)), np.array(logs), 1)[0])


def rolling_features(r: pd.Series, w_pe: int = 60, w_vr: int = 120, w_h: int = 250) -> pd.DataFrame:
    """Features causales à chaque date t (fenêtres se terminant à t inclus)."""
    out = pd.DataFrame(index=r.index)
    rr = r.to_numpy(dtype=float)
    n = len(rr)
    vr, hh, pe = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n):
        if t + 1 >= w_vr:
            w = rr[t - w_vr + 1 : t + 1]
            if np.isfinite(w).all():
                vr[t] = var_ratio(w, 5)
        if t + 1 >= w_h:
            w = rr[t - w_h + 1 : t + 1]
            if np.isfinite(w).all():
                hh[t] = hurst_vt(w)
        if t + 1 >= w_pe:
            w = rr[t - w_pe + 1 : t + 1]
            if np.isfinite(w).all():
                pe[t] = perm_entropy_window(w)
    out["vr5"] = vr
    out["hurst"] = hh
    out["pe4"] = pe
    return out


def main() -> int:
    cl, sp = load_closes_ends()
    feats = {}
    for sym in ASSETS:
        px = daily_close(cl, sym)
        r = px.pct_change().dropna()
        f = rolling_features(r)
        f["close"] = px
        feats[sym] = f
        print(sym, "features done", flush=True)
    allf = pd.concat(feats, names=["symbol", "date"]).reset_index()
    allf.to_parquet(V3_DATA / "features_regime.parquet", index=False)

    # ---- gating 1 : spillover session US -> open DEU (jour suivant)
    us = local_hour_wide(cl["USA500.IDX-USD"], "ny")
    eu = local_hour_wide(cl["DEU.IDX-EUR"], "berlin")
    r_us = us[16] / us[10] - 1.0
    r_eu_open = eu[10] / eu[8] - 1.0
    df = pd.concat({"us": r_us, "eu_next": r_eu_open.shift(-1)}, axis=1).sort_index()
    df["trade"] = np.sign(df["us"]) * df["eu_next"] * 1e4
    f_us = feats["USA500.IDX-USD"]
    for col in ("vr5", "hurst", "pe4"):
        df[col] = f_us[col].reindex(df.index)
    yrs = np.asarray(df.index.year)
    gating = {"spillover_us_to_deu": {"all": stats_block(df["trade"].to_numpy(), np.zeros(len(df)), yrs)}}
    for col in ("vr5", "hurst", "pe4"):
        x = df[col].to_numpy()
        med = np.nanmedian(x)
        for nm, m in (("low", x <= med), ("high", x > med)):
            gating["spillover_us_to_deu"][f"{col}_{nm}"] = stats_block(
                df["trade"].to_numpy()[m], np.zeros(int(m.sum())), yrs[m]
            )
        print(
            "gate",
            col,
            {
                nm: round(gating["spillover_us_to_deu"][f"{col}_{nm}"].get("gross_bps", float("nan")), 2)
                for nm in ("low", "high")
            },
            flush=True,
        )

    # ---- gating 2 : fixing London CAD post_4h, 3 derniers jours ouvrés du mois (TOM), conditionné au régime CAD
    ccy = ccy_prices(cl)
    spc = spread_for_ccy(sp)
    dates = pd.DatetimeIndex(cl.index.normalize().unique()).sort_values()
    dates = dates[dates.day_of_week < 5]
    tom = last_biz_days_of_month(dates)
    fixT = pd.DatetimeIndex([local_utc_times(d, "london", 16, 0) for d in dates])
    T1, T2 = fixT, fixT + pd.Timedelta(hours=4)
    p1 = ccy["CAD"].reindex(T1).to_numpy(float)
    p2 = ccy["CAD"].reindex(T2).to_numpy(float)
    s1 = spc["CAD"].reindex(T1).to_numpy(float)
    s2 = spc["CAD"].reindex(T2).to_numpy(float)
    g = (p2 / p1 - 1.0) * 1e4
    c = 0.5 * (s1 + s2) + 1.0
    m_tom = np.array([d in tom for d in dates])
    st_all = stats_block(g[m_tom], c[m_tom], np.asarray(dates.year)[m_tom])
    gating["london_cad_tom_post4h"] = {"all": st_all}
    f_cad = feats["USDCAD"]  # CAD vs USD : régime de la devise CAD
    for col in ("vr5", "hurst", "pe4"):
        xv = f_cad[col].reindex(dates).to_numpy()
        med = np.nanmedian(xv[m_tom])
        for nm, mm in (("low", xv <= med), ("high", xv > med)):
            m = m_tom & mm
            gating["london_cad_tom_post4h"][f"{col}_{nm}"] = stats_block(g[m], c[m], np.asarray(dates.year)[m])
        print(
            "gate CAD",
            col,
            {
                nm: (
                    round(gating["london_cad_tom_post4h"][f"{col}_{nm}"].get("gross_bps", float("nan")), 2),
                    round(gating["london_cad_tom_post4h"][f"{col}_{nm}"].get("t_gross", float("nan")), 2),
                )
                for nm in ("low", "high")
            },
            flush=True,
        )
    save_json("gate2_gating.json", gating)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
