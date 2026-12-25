"""OROCHI v3 — PORTE 2, étude 2 : ITSM (Intraday Time-Series Momentum, Gao et al. 2018 / Baltussen et al. 2021).

Sur indices (heures officielles locales) et commodités, contrôle sur FX :
 - signal A = signe du rendement de la 1re heure de session
 - signal B = signe du rendement depuis la clôture précédente (jusqu'au début de la dernière heure)
 - cibles   = rendement de la dernière heure, des 2 dernières heures
Découpe par tercile de volatilité réalisée 20 jours précédents (causal).
Sortie : reports/v3/gate2_itsm.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import TZ, save_json, stats_block  # noqa: E402
from v3.event_studies.common import load_closes_ends  # noqa: E402

ASSETS = {
    # symbol -> (tz, h_open, h_close)
    "USA500.IDX-USD": ("ny", 9, 16),
    "USATECH.IDX-USD": ("ny", 9, 16),
    "USA30.IDX-USD": ("ny", 9, 16),
    "DEU.IDX-EUR": ("berlin", 9, 17),
    "FRA.IDX-EUR": ("berlin", 9, 17),
    "EUS.IDX-EUR": ("berlin", 9, 17),
    "GBR.IDX-GBP": ("london", 8, 16),
    "JPN.IDX-JPY": ("tokyo", 9, 15),
    "AUS.IDX-AUD": ("sydney", 10, 16),
    "XAUUSD": ("ny", 9, 16),
    "XAGUSD": ("ny", 9, 16),
    "BRENT.CMD-USD": ("london", 8, 16),
    "LIGHT.CMD-USD": ("ny", 9, 16),
    "COPPER.CMD-USD": ("london", 8, 16),
    # contrôles FX
    "EURUSD": ("london", 8, 16),
    "USDJPY": ("tokyo", 9, 15),
}


def local_hour_wide(s: pd.Series, tz_name: str) -> pd.DataFrame:
    idx = pd.DatetimeIndex(s.index).tz_localize("UTC").tz_convert(TZ[tz_name])
    d = pd.DatetimeIndex(idx.date)
    df = pd.DataFrame({"d": d, "h": idx.hour.to_numpy(), "v": s.to_numpy()})
    return df.pivot_table(index="d", columns="h", values="v", aggfunc="last")


def main() -> int:
    cl, sp = load_closes_ends()
    out: dict = {}
    for sym, (tz, ho, hc) in ASSETS.items():
        need = [ho, ho + 1, hc - 2, hc - 1, hc]
        if any(h not in cl.columns for h in need):
            pass
        cw = local_hour_wide(cl[sym], tz)
        sw = local_hour_wide(sp[sym], tz)
        miss = [h for h in need if h not in cw.columns]
        if miss:
            out[sym] = {"error": f"heures manquantes {miss}"}
            continue
        r_first = cw[ho + 1] / cw[ho] - 1.0
        r_last = cw[hc] / cw[hc - 1] - 1.0
        r_last2 = cw[hc] / cw[hc - 2] - 1.0
        dret = cw[hc] / cw[hc].shift(1) - 1.0
        vol20 = dret.rolling(20, min_periods=10).std().shift(1)
        vv = vol20.dropna().to_numpy()
        q33, q67 = np.nanquantile(vv, [0.33, 0.67]) if len(vv) >= 50 else (np.nan, np.nan)
        dates = cw.index
        yrs = np.asarray(dates.year)
        res: dict = {
            "tz": tz,
            "h_open": ho,
            "h_close": hc,
            "n_days": len(dates),
            "vol20_q33": float(q33),
            "vol20_q67": float(q67),
        }
        # NB : chaque signal est évalué à l'HEURE D'ENTRÉE de la cible (aucun recouvrement).
        for tgt_name, tgt, he, hx in (("last_hour", r_last, hc - 1, hc), ("last_2h", r_last2, hc - 2, hc)):
            sig_a = np.sign(r_first)
            sig_b = np.sign(cw[he] / cw[hc].shift(1) - 1.0)  # depuis la clôture précédente jusqu'à l'entrée
            for sig_name, sig in (("first_hour", sig_a), ("since_prev_close", sig_b)):
                res.setdefault(sig_name, {})
                g = (sig * tgt * 1e4).to_numpy(dtype=float)
                cost = (0.5 * (sw[he] + sw[hx]) + 1.0).to_numpy(dtype=float)
                st = stats_block(g, cost, yrs)
                # terciles de vol
                v = vol20.to_numpy()
                m_lo = v <= q33
                m_hi = v >= q67
                st_lo = stats_block(g[m_lo], cost[m_lo], yrs[m_lo])
                st_hi = stats_block(g[m_hi], cost[m_hi], yrs[m_hi])
                st["vol_tercile_low"] = {k: st_lo.get(k) for k in ("n", "gross_bps", "net_bps", "t_gross", "t_net")}
                st["vol_tercile_high"] = {k: st_hi.get(k) for k in ("n", "gross_bps", "net_bps", "t_gross", "t_net")}
                res[sig_name][tgt_name] = st
        out[sym] = res
        a = res.get("first_hour", {}).get("last_hour", {})
        if "gross_bps" in a:
            print(
                f"{sym:16s} A→last: n={a['n']} gross={a['gross_bps']:.2f} net={a['net_bps']:.2f} "
                f"tg={a['t_gross']:.2f} tn={a['t_net']:.2f} | lowvol {a['vol_tercile_low']['gross_bps']:.2f} "
                f"highvol {a['vol_tercile_high']['gross_bps']:.2f}",
                flush=True,
            )
    save_json("gate2_itsm.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
