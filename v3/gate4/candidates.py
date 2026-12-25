"""OROCHI v3 — PORTE 4 : construction des tables d'événements candidates (features causales communes).

Colonnes communes : candidate, date, entry_utc, exit_utc, gross_ret_bps, cost_bps_exact, net_ret_bps,
spread_entry_bps, sigma_t_bps, sigma_floor_bps, vr5, pe4, hurst, sig_z.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import V3_DATA  # noqa: E402
from v3.event_studies.common import ccy_prices, load_closes_ends, local_utc_times, spread_for_ccy  # noqa: E402
from v3.event_studies.study_itsm import local_hour_wide  # noqa: E402


def _sigma_pack(px: pd.Series, w: int = 96) -> tuple[pd.Series, float]:
    r = px.pct_change(fill_method=None)
    sig = r.rolling(w, min_periods=w).std()
    return sig, float(sig.quantile(0.10))


def _feat(feats: pd.DataFrame, sym: str, col: str) -> pd.Series:
    f = feats[(feats["symbol"] == sym)][["date", col]].set_index("date")[col]
    return f


def build_all() -> pd.DataFrame:
    cl, sp = load_closes_ends()
    ccy = ccy_prices(cl)
    spc = spread_for_ccy(sp)
    feats = pd.read_parquet(V3_DATA / "features_regime.parquet")
    frames = []

    # ---------- A. CAD TOM post-4h (labels existants)
    d = pd.read_parquet(V3_DATA / "labels_fixing_cad_tom_post4h.parquet")
    f = pd.DataFrame(
        {
            "candidate": "cad_tom_post4h",
            "date": pd.to_datetime(d["date"]),
            "entry_utc": pd.to_datetime(d["entry_utc"]),
            "exit_utc": pd.to_datetime(d["exit_utc"]),
            "gross_ret_bps": d["gross_ret_bps"],
            "cost_bps_exact": d["cost_bps_exact"],
            "spread_entry_bps": spc["CAD"].reindex(pd.DatetimeIndex(d["entry_utc"])).to_numpy(),
            "sigma_t_bps": d["sigma_t_bps"],
            "sigma_floor_bps": d["sigma_floor_bps"],
            "vr5": d["vr5"],
            "pe4": d["pe4"],
            "hurst": d["hurst"],
        }
    )
    prev24 = (ccy["CAD"] / ccy["CAD"].shift(24) - 1.0).reindex(pd.DatetimeIndex(d["entry_utc"])).to_numpy()
    f["sig_z"] = prev24 * 1e4 / np.maximum(d["sigma_t_bps"].to_numpy(), 1e-9) / np.sqrt(24.0)
    frames.append(f)

    # ---------- D. CHF Frankfurt pre-2h (labels existants)
    d = pd.read_parquet(V3_DATA / "labels_fixing_chf_frankfurt_pre2h.parquet")
    f = pd.DataFrame(
        {
            "candidate": "chf_pre2h",
            "date": pd.to_datetime(d["date"]),
            "entry_utc": pd.to_datetime(d["entry_utc"]),
            "exit_utc": pd.to_datetime(d["exit_utc"]),
            "gross_ret_bps": d["gross_ret_bps"],
            "cost_bps_exact": d["cost_bps_exact"],
            "spread_entry_bps": spc["CHF"].reindex(pd.DatetimeIndex(d["entry_utc"])).to_numpy(),
            "sigma_t_bps": d["sigma_t_bps"],
            "sigma_floor_bps": d["sigma_floor_bps"],
            "vr5": _feat(feats, "USDCHF", "vr5").reindex(pd.to_datetime(d["date"])).to_numpy(),
            "pe4": _feat(feats, "USDCHF", "pe4").reindex(pd.to_datetime(d["date"])).to_numpy(),
            "hurst": _feat(feats, "USDCHF", "hurst").reindex(pd.to_datetime(d["date"])).to_numpy(),
        }
    )
    prev24 = (ccy["CHF"] / ccy["CHF"].shift(24) - 1.0).reindex(pd.DatetimeIndex(d["entry_utc"])).to_numpy()
    f["sig_z"] = prev24 * 1e4 / np.maximum(d["sigma_t_bps"].to_numpy(), 1e-9) / np.sqrt(24.0)
    frames.append(f)

    # ---------- E. EUR London post-4h (labels existants)
    d = pd.read_parquet(V3_DATA / "labels_fixing_eur_london_post4h.parquet")
    f = pd.DataFrame(
        {
            "candidate": "eur_post4h",
            "date": pd.to_datetime(d["date"]),
            "entry_utc": pd.to_datetime(d["entry_utc"]),
            "exit_utc": pd.to_datetime(d["exit_utc"]),
            "gross_ret_bps": d["gross_ret_bps"],
            "cost_bps_exact": d["cost_bps_exact"],
            "spread_entry_bps": spc["EUR"].reindex(pd.DatetimeIndex(d["entry_utc"])).to_numpy(),
            "sigma_t_bps": d["sigma_t_bps"],
            "sigma_floor_bps": d["sigma_floor_bps"],
            "vr5": _feat(feats, "EURUSD", "vr5").reindex(pd.to_datetime(d["date"])).to_numpy(),
            "pe4": _feat(feats, "EURUSD", "pe4").reindex(pd.to_datetime(d["date"])).to_numpy(),
            "hurst": _feat(feats, "EURUSD", "hurst").reindex(pd.to_datetime(d["date"])).to_numpy(),
        }
    )
    prev24 = (ccy["EUR"] / ccy["EUR"].shift(24) - 1.0).reindex(pd.DatetimeIndex(d["entry_utc"])).to_numpy()
    f["sig_z"] = prev24 * 1e4 / np.maximum(d["sigma_t_bps"].to_numpy(), 1e-9) / np.sqrt(24.0)
    frames.append(f)

    # ---------- B. EUR asymétrie sign-flip combinée (short dom + long for)
    d = pd.read_parquet(V3_DATA / "labels_asym_eur_signflip.parquet")
    dom = pd.read_parquet(V3_DATA / "labels_asym_eur_domestic.parquet")[["date", "sigma_t_bps", "sigma_floor_bps"]]
    d = d.merge(dom, on="date", how="left")
    entry = pd.DatetimeIndex(d["entry_short_utc"])
    exits = pd.Series(entry).shift(-1).to_numpy()
    f = pd.DataFrame(
        {
            "candidate": "eur_asym_comb",
            "date": pd.to_datetime(d["date"]),
            "entry_utc": entry,
            "exit_utc": exits,
            "gross_ret_bps": d["gross_comb_bps"],
            "cost_bps_exact": d["cost_comb_bps"],
            "spread_entry_bps": spc["EUR"].reindex(entry).to_numpy(),
            "sigma_t_bps": d["sigma_t_bps"].to_numpy(),
            "sigma_floor_bps": d["sigma_floor_bps"].to_numpy(),
            "vr5": _feat(feats, "EURUSD", "vr5").reindex(pd.to_datetime(d["date"])).to_numpy(),
            "pe4": _feat(feats, "EURUSD", "pe4").reindex(pd.to_datetime(d["date"])).to_numpy(),
            "hurst": _feat(feats, "EURUSD", "hurst").reindex(pd.to_datetime(d["date"])).to_numpy(),
        }
    )
    prev24 = (ccy["EUR"] / ccy["EUR"].shift(24) - 1.0).reindex(entry).to_numpy()
    f["sig_z"] = prev24 * 1e4 / np.maximum(d["sigma_t_bps"].to_numpy(), 1e-9) / np.sqrt(24.0)
    f = f[f["exit_utc"].notna()]
    frames.append(f)

    # ---------- C. Spillover USA500 (NY 10→16) → EURUSD (Berlin 09→16) J+1, signe
    us = local_hour_wide(cl["USA500.IDX-USD"], "ny")
    r_us = (us[16] / us[10] - 1.0).dropna()
    eu = local_hour_wide(cl["EURUSD"], "berlin")
    eu_dates = pd.DatetimeIndex(eu.index).sort_values()
    nxt = np.clip(eu_dates.searchsorted(pd.DatetimeIndex(r_us.index), side="right"), 0, len(eu_dates) - 1)
    nd = eu_dates[nxt]
    T1 = pd.DatetimeIndex([local_utc_times(pd.Timestamp(x), "berlin", 9, 0) for x in nd])
    T2 = pd.DatetimeIndex([local_utc_times(pd.Timestamp(x), "berlin", 16, 0) for x in nd])
    p1 = cl["EURUSD"].reindex(T1).to_numpy(float)
    p2 = cl["EURUSD"].reindex(T2).to_numpy(float)
    s1 = sp["EURUSD"].reindex(T1).to_numpy(float)
    s2 = sp["EURUSD"].reindex(T2).to_numpy(float)
    ret = (p2 / p1 - 1.0) * 1e4
    sig = np.sign(r_us.to_numpy())
    gross = sig * ret
    cost = 0.5 * (s1 + s2) + 1.0
    sig_e, fl_e = _sigma_pack(ccy["EUR"])
    sig_t = sig_e.reindex(T1).to_numpy(float)
    sig_t = np.where(np.isfinite(sig_t), sig_t, fl_e) * 1e4
    sig_floor = float(fl_e * 1e4)
    sig_us = r_us.rolling(20, min_periods=15).std().shift(1).to_numpy()
    f = pd.DataFrame(
        {
            "candidate": "spill_eurusd_0916",
            "date": pd.DatetimeIndex(r_us.index),
            "entry_utc": T1,
            "exit_utc": T2,
            "gross_ret_bps": gross,
            "cost_bps_exact": cost,
            "spread_entry_bps": s1,
            "sigma_t_bps": sig_t,
            "sigma_floor_bps": sig_floor,
            "vr5": _feat(feats, "USA500.IDX-USD", "vr5").reindex(pd.DatetimeIndex(r_us.index)).to_numpy(),
            "pe4": _feat(feats, "USA500.IDX-USD", "pe4").reindex(pd.DatetimeIndex(r_us.index)).to_numpy(),
            "hurst": _feat(feats, "USA500.IDX-USD", "hurst").reindex(pd.DatetimeIndex(r_us.index)).to_numpy(),
            "sig_z": r_us.to_numpy() / np.where(np.isfinite(sig_us), sig_us, np.nan),
            "us_ret": r_us.to_numpy(),
        }
    )
    f = f[np.isfinite(f["gross_ret_bps"]) & np.isfinite(f["cost_bps_exact"])].reset_index(drop=True)
    frames.append(f)

    out = pd.concat(frames, ignore_index=True)
    out["net_ret_bps"] = out["gross_ret_bps"] - out["cost_bps_exact"]
    out["net_stress2_bps"] = out["gross_ret_bps"] - 2.0 * out["cost_bps_exact"]
    out["candidate"] = out["candidate"].astype("category")
    return out


if __name__ == "__main__":
    df = build_all()
    df.to_parquet(V3_DATA / "gate4_events.parquet", index=False)
    print(
        df.groupby("candidate", observed=True)
        .agg(n=("gross_ret_bps", "size"), net=("net_ret_bps", "mean"))
        .round(3)
        .to_string()
    )
