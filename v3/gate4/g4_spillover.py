"""OROCHI v3 — PORTE 4.1 : exécution du spillover USA500 séance → Europe J+1 (fenêtres & proxies moins chers).

Signal : sign(USA500 10:00→16:00 NY) (+ variante standardisée par vol passée z = r_us / σ_20j).
Sortie : reports/v3/gate4_spillover.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import save_json, stats_block  # noqa: E402
from v3.event_studies.common import load_closes_ends, local_utc_times  # noqa: E402
from v3.event_studies.study_itsm import local_hour_wide  # noqa: E402

TARGETS = {
    "DEU.IDX-EUR": ("berlin", [(8, 12), (9, 12), (9, 16), (10, 17)]),
    "GBR.IDX-GBP": ("london", [(8, 12), (9, 12), (9, 16), (10, 16)]),
    "FRA.IDX-EUR": ("berlin", [(8, 12), (9, 12), (9, 16), (10, 17)]),
    "EURUSD": ("berlin", [(8, 12), (9, 12), (9, 16), (10, 17)]),
    "EURJPY": ("berlin", [(8, 12), (9, 12), (9, 16), (10, 17)]),
    "AUDJPY": ("berlin", [(8, 12), (9, 12), (9, 16), (10, 17)]),
    "USDCAD": ("berlin", [(8, 12), (9, 12), (9, 16), (10, 17)]),
}


def main() -> int:
    cl, sp = load_closes_ends()
    us = local_hour_wide(cl["USA500.IDX-USD"], "ny")
    r_us = (us[16] / us[10] - 1.0).dropna()
    sigma = r_us.rolling(20, min_periods=15).std().shift(1)
    z = (r_us / sigma).dropna()
    r_us = r_us.reindex(z.index)
    yrs_us = np.asarray(pd.DatetimeIndex(r_us.index).year)

    out: dict = {"n_signal_days": len(r_us), "targets": {}}
    kept = []
    for tgt, (tz, windows) in TARGETS.items():
        cw = local_hour_wide(cl[tgt], tz)
        local_dates = pd.DatetimeIndex(cw.index).sort_values()
        # date de bourse suivante pour chaque date US
        nxt = local_dates.searchsorted(pd.DatetimeIndex(r_us.index), side="right")
        nxt = np.clip(nxt, 0, len(local_dates) - 1)
        ndates = local_dates[nxt]

        out["targets"][tgt] = {"tz": tz, "windows": {}}
        for hi, ho in windows:
            P1, P2, S1, S2 = [], [], [], []
            for d in ndates:
                T1 = local_utc_times(pd.Timestamp(d), tz, hi, 0)
                T2 = local_utc_times(pd.Timestamp(d), tz, ho, 0)
                P1.append(cl[tgt].get(T1, np.nan))
                P2.append(cl[tgt].get(T2, np.nan))
                S1.append(sp[tgt].get(T1, np.nan))
                S2.append(sp[tgt].get(T2, np.nan))
            p1, p2 = np.array(P1, float), np.array(P2, float)
            s1, s2 = np.array(S1, float), np.array(S2, float)
            ret = (p2 / p1 - 1.0) * 1e4
            cost1 = 0.5 * (s1 + s2) + 1.0
            ok = np.isfinite(ret) & np.isfinite(cost1) & np.isfinite(r_us.to_numpy())
            x = r_us.to_numpy()[ok]
            zz = z.reindex(r_us.index).to_numpy()[ok]
            rr = ret[ok]
            cc = cost1[ok]
            yy = yrs_us[ok]
            corr = float(np.corrcoef(x, rr)[0, 1]) if ok.sum() > 10 else float("nan")

            # variante A : pos = sign(r_us)
            posA = np.sign(x)
            gA = posA * rr
            cA = np.abs(posA) * cc
            stA = stats_block(gA, cA, yy)
            # variante B : pos = clip(z, ±2) (standardisée par vol passée)
            posB = np.clip(zz, -2.0, 2.0)
            gB = posB * rr
            cB = np.abs(posB) * cc
            stB = stats_block(gB, cB, yy)
            wkey = f"{hi:02d}-{ho:02d}"
            out["targets"][tgt]["windows"][wkey] = {
                "corr": round(corr, 4),
                "sign": {
                    k: stA.get(k)
                    for k in (
                        "n",
                        "gross_bps",
                        "cost_bps",
                        "net_bps",
                        "net_stress2_bps",
                        "t_gross",
                        "t_net",
                        "t_net2",
                        "hit_net",
                        "years",
                    )
                },
                "volz": {
                    k: stB.get(k)
                    for k in (
                        "n",
                        "gross_bps",
                        "cost_bps",
                        "net_bps",
                        "net_stress2_bps",
                        "t_gross",
                        "t_net",
                        "t_net2",
                        "hit_net",
                        "years",
                    )
                },
            }
            if (stA.get("gross_bps", -1) > stA.get("cost_bps", 1e9)) or (stA.get("t_net", -9) >= 1.5):
                kept.append((tgt, wkey, "sign", stA.get("net_bps"), stA.get("t_net")))
            if (stB.get("gross_bps", -1) > stB.get("cost_bps", 1e9)) or (stB.get("t_net", -9) >= 1.5):
                kept.append((tgt, wkey, "volz", stB.get("net_bps"), stB.get("t_net")))
    out["kept"] = [
        {"target": t, "window": w, "variant": v, "net_bps": round(float(n), 3), "t_net": round(float(tn), 2)}
        for t, w, v, n, tn in kept
    ]
    save_json("gate4_spillover.json", out)

    rows = []
    for tgt in TARGETS:
        for w, d in out["targets"][tgt]["windows"].items():
            a = d["sign"]
            if "net_bps" in a:
                rows.append(
                    (
                        a["t_net"] if np.isfinite(a["t_net"]) else -99,
                        tgt,
                        w,
                        d["corr"],
                        a["gross_bps"],
                        a["cost_bps"],
                        a["net_bps"],
                        a["net_stress2_bps"],
                        a["t_net"],
                        a["years"]["n_pos_years"],
                        a["years"]["n_years"],
                    )
                )
    rows.sort(reverse=True)
    print("n signal days", out["n_signal_days"])
    for r in rows[:15]:
        print(
            f"{r[1]:13s} {r[2]} corr {r[3]:+.3f} gross {r[4]:6.2f} cost {r[5]:5.2f} net {r[6]:6.2f} "
            f"s2 {r[7]:7.2f} tn {r[8]:5.2f} {r[9]}/{r[10]}"
        )
    print("KEPT", out["kept"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
