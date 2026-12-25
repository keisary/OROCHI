"""OROCHI v3 — PORTE 3 : labels 1:1 alignés sur l'exécution réelle pour les mécanismes RETENU / CONDITIONNEL.

Mécanismes (Porte 2) :
  1. fixing_cad_tom_post4h      : London 16:00 fix, CAD, TOM (3 derniers jours ouvrés du mois), [fix → fix+4h]
  2. spillover_us_deu_open      : signe de la séance US (USA500 10:00→16:00 NY) → open DEU (08:00→10:00 Berlin J+1)
  3. fixing_chf_frankfurt_pre2h : Frankfurt 16:00 fix, CHF, [fix−2h → fix]
  4. fixing_eur_london_post4h   : London 16:00 fix, EUR, [fix → fix+4h]
  5. asym_eur_domestic          : EUR session domestique (08:00→17:00 Berlin)

Chaque parquet : date, asset/pair, entry_utc, exit_utc, gross_ret_bps, cost_bps_exact, net_ret_bps,
net_stress2_bps, beats_cost, sigma_t_bps, sigma_floor_bps, ret_norm, (+ colonnes de régime si dispo).
Sorties : data/v3/labels_<nom>.parquet + reports/v3/gate3_labels.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import V3_DATA, save_json  # noqa: E402
from v3.event_studies.common import (  # noqa: E402
    ccy_prices,
    last_biz_days_of_month,
    load_closes_ends,
    local_utc_times,
    spread_for_ccy,
)
from v3.event_studies.study_itsm import local_hour_wide  # noqa: E402

H96 = 96  # fenêtre σ (heures)


def sigma_pack(px: pd.Series, w: int = H96) -> tuple[pd.Series, float]:
    r = px.pct_change(fill_method=None)
    sig = r.rolling(w, min_periods=w).std()
    floor = float(sig.quantile(0.10))
    return sig, floor


def build_frame(
    dates: pd.DatetimeIndex,
    T1: pd.DatetimeIndex,
    T2: pd.DatetimeIndex,
    px: pd.Series,
    sp: pd.Series,
    sig: pd.Series,
    floor: float,
    hours: float,
    extra: dict | None = None,
    side_mult: np.ndarray | None = None,
) -> pd.DataFrame:
    p1 = px.reindex(T1).to_numpy(float)
    p2 = px.reindex(T2).to_numpy(float)
    s1 = sp.reindex(T1).to_numpy(float)
    s2 = sp.reindex(T2).to_numpy(float)
    gross = (p2 / p1 - 1.0) * 1e4
    if side_mult is not None:
        gross = side_mult * gross
    cost = 0.5 * (s1 + s2) + 1.0
    st = sig.reindex(T1).to_numpy(float)
    st = np.where(np.isfinite(st), st, floor)
    sig_bps = np.maximum(st, floor) * 1e4
    df = pd.DataFrame(
        {
            "date": dates,
            "entry_utc": T1,
            "exit_utc": T2,
            "gross_ret_bps": gross,
            "cost_bps_exact": cost,
            "net_ret_bps": gross - cost,
            "net_stress2_bps": gross - 2.0 * cost,
            "sigma_t_bps": st * 1e4,
            "sigma_floor_bps": floor * 1e4,
            "ret_norm": gross / (sig_bps * np.sqrt(hours)),
        }
    )
    df["beats_cost"] = (df["net_ret_bps"] > 0).astype("int8")
    if extra:
        for k, v in extra.items():
            df[k] = v
    df = df[np.isfinite(df["gross_ret_bps"]) & np.isfinite(df["cost_bps_exact"])].reset_index(drop=True)
    return df


def main() -> int:
    cl, sp = load_closes_ends()
    ccy = ccy_prices(cl)
    spc = spread_for_ccy(sp)
    feats = pd.read_parquet(V3_DATA / "features_regime.parquet")
    f_by = {s: g.set_index("date") for s, g in feats.groupby("symbol")}

    dates = pd.DatetimeIndex(cl.index.normalize().unique()).sort_values()
    dates = dates[dates.day_of_week < 5]
    tom = last_biz_days_of_month(dates)
    m_tom = np.array([d in tom for d in dates])

    summary: dict = {}
    # ---------- 1. fixing_cad_tom_post4h
    fixL = pd.DatetimeIndex([local_utc_times(d, "london", 16, 0) for d in dates])
    sig_cad, fl_cad = sigma_pack(ccy["CAD"])
    d1 = build_frame(
        dates[m_tom], fixL[m_tom], fixL[m_tom] + pd.Timedelta(hours=4), ccy["CAD"], spc["CAD"], sig_cad, fl_cad, 4.0
    )
    for col in ("vr5", "hurst", "pe4"):
        d1[col] = f_by["USDCAD"][col].reindex(pd.DatetimeIndex(d1["date"])).to_numpy()
    d1["pe4_low"] = (d1["pe4"] <= np.nanmedian(d1["pe4"])).astype("int8")
    d1["vr5_high"] = (d1["vr5"] >= np.nanmedian(d1["vr5"])).astype("int8")
    d1["asset"] = "CAD"
    d1["pair"] = "USDCAD"
    d1.to_parquet(V3_DATA / "labels_fixing_cad_tom_post4h.parquet", index=False)
    summary["fixing_cad_tom_post4h"] = {
        "rows": len(d1),
        "net_mean": float(d1["net_ret_bps"].mean()),
        "beats_cost_share": float(d1["beats_cost"].mean()),
    }

    # ---------- 2. spillover_us_deu_open
    us = local_hour_wide(cl["USA500.IDX-USD"], "ny")
    eu = local_hour_wide(cl["DEU.IDX-EUR"], "berlin")
    spe = local_hour_wide(sp["DEU.IDX-EUR"], "berlin")
    r_us = us[16] / us[10] - 1.0
    r_eu = eu[10] / eu[8] - 1.0
    df = pd.concat(
        {"us": r_us, "eu_next": r_eu.shift(-1), "sp8": spe[8].shift(-1), "sp10": spe[10].shift(-1)}, axis=1
    ).sort_index()
    df = df.reindex(dates)
    m = df["us"].notna() & df["eu_next"].notna()
    dd = dates[m]
    sig_deu, fl_deu = sigma_pack(pd.Series(cl["DEU.IDX-EUR"].to_numpy(), index=cl.index).dropna())
    # timestamps UTC des entrées/sorties : 08:00 / 10:00 Berlin du jour de BOURSE SUIVANT
    eu_idx = pd.DatetimeIndex(eu.index).sort_values()
    nxt = eu_idx.searchsorted(pd.DatetimeIndex(dd), side="right")
    nxt = np.clip(nxt, 0, len(eu_idx) - 1)
    ndates = eu_idx[nxt]
    T1 = pd.DatetimeIndex([local_utc_times(pd.Timestamp(d), "berlin", 8, 0) for d in ndates])
    T2 = pd.DatetimeIndex([local_utc_times(pd.Timestamp(d), "berlin", 10, 0) for d in ndates])
    gross = np.sign(df["us"].to_numpy()[m]) * df["eu_next"].to_numpy()[m] * 1e4
    cost = 0.5 * (df["sp8"].to_numpy()[m] + df["sp10"].to_numpy()[m]) + 1.0
    sigd = sig_deu.copy()
    sigd.index = pd.DatetimeIndex(sigd.index).normalize()
    sigd = sigd.groupby(level=0).last()
    stv = sigd.reindex(pd.DatetimeIndex(dd)).to_numpy(float)
    stv = np.where(np.isfinite(stv), stv, fl_deu)
    d2 = pd.DataFrame(
        {
            "date": dd,
            "trade_date": ndates,
            "entry_utc": T1,
            "exit_utc": T2,
            "signal": np.sign(df["us"].to_numpy()[m]).astype("int8"),
            "gross_ret_bps": gross,
            "cost_bps_exact": cost,
            "net_ret_bps": gross - cost,
            "net_stress2_bps": gross - 2.0 * cost,
            "sigma_t_bps": stv * 1e4,
            "sigma_floor_bps": fl_deu * 1e4,
            "ret_norm": gross / (np.maximum(stv, fl_deu) * 1e4 * np.sqrt(2.0)),
        }
    )
    d2 = d2[np.isfinite(d2["gross_ret_bps"]) & np.isfinite(d2["cost_bps_exact"])].reset_index(drop=True)
    d2["beats_cost"] = (d2["net_ret_bps"] > 0).astype("int8")
    d2["vr5"] = f_by["USA500.IDX-USD"]["vr5"].reindex(pd.DatetimeIndex(d2["date"])).to_numpy()
    d2["asset"] = "DEU.IDX-EUR"
    d2.to_parquet(V3_DATA / "labels_spillover_us_deu_open.parquet", index=False)
    summary["spillover_us_deu_open"] = {
        "rows": len(d2),
        "net_mean": float(d2["net_ret_bps"].mean()),
        "beats_cost_share": float(d2["beats_cost"].mean()),
    }

    # ---------- 3. fixing_chf_frankfurt_pre2h
    fixF = pd.DatetimeIndex([local_utc_times(d, "berlin", 16, 0) for d in dates])
    sig_chf, fl_chf = sigma_pack(ccy["CHF"])
    d3 = build_frame(dates, fixF - pd.Timedelta(hours=2), fixF, ccy["CHF"], spc["CHF"], sig_chf, fl_chf, 2.0)
    d3["asset"] = "CHF"
    d3["pair"] = "USDCHF"
    d3.to_parquet(V3_DATA / "labels_fixing_chf_frankfurt_pre2h.parquet", index=False)
    summary["fixing_chf_frankfurt_pre2h"] = {
        "rows": len(d3),
        "net_mean": float(d3["net_ret_bps"].mean()),
        "beats_cost_share": float(d3["beats_cost"].mean()),
    }

    # ---------- 4. fixing_eur_london_post4h
    sig_eur, fl_eur = sigma_pack(ccy["EUR"])
    d4 = build_frame(dates, fixL, fixL + pd.Timedelta(hours=4), ccy["EUR"], spc["EUR"], sig_eur, fl_eur, 4.0)
    d4["asset"] = "EUR"
    d4["pair"] = "EURUSD"
    d4.to_parquet(V3_DATA / "labels_fixing_eur_london_post4h.parquet", index=False)
    summary["fixing_eur_london_post4h"] = {
        "rows": len(d4),
        "net_mean": float(d4["net_ret_bps"].mean()),
        "beats_cost_share": float(d4["beats_cost"].mean()),
    }

    # ---------- 5. asym_eur_domestic
    euw = local_hour_wide(cl["EURUSD"], "berlin")
    dd5 = pd.DatetimeIndex(euw.index)
    T1 = pd.DatetimeIndex([local_utc_times(pd.Timestamp(d), "berlin", 8, 0) for d in dd5])
    T2 = pd.DatetimeIndex([local_utc_times(pd.Timestamp(d), "berlin", 17, 0) for d in dd5])
    d5 = build_frame(dd5, T1, T2, ccy["EUR"], spc["EUR"], sig_eur, fl_eur, 9.0)
    d5["asset"] = "EUR"
    d5["pair"] = "EURUSD"
    d5.to_parquet(V3_DATA / "labels_asym_eur_domestic.parquet", index=False)
    summary["asym_eur_domestic"] = {
        "rows": len(d5),
        "net_mean": float(d5["net_ret_bps"].mean()),
        "beats_cost_share": float(d5["beats_cost"].mean()),
    }

    # purge/embargo : règle documentée
    summary["_purge_rule"] = {
        "rule": "train rows must satisfy exit_utc <= test_start - 1h (aucun recouvrement de fenêtre avec le test)",
        "embargo": "1 heure après la fin de chaque fenêtre d'entraînement ; événements quotidiens "
        "(1/jour) : pas de recouvrement entre événements successifs",
        "window_max_hours": 9,
    }
    save_json("gate3_labels.json", summary)
    for k, v in summary.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
