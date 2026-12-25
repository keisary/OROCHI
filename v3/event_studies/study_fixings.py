"""OROCHI v3 — PORTE 2, étude 1 : fixings FX (WMR London 16:00, Frankfurt/ECB 16:00, Tokyo 09:55).

Dérive pré-fixing et retournement post-fixing pour les 8 devises (G7 + indice USD) ; sous-échantillons
Turn-of-Month (3 derniers jours ouvrés) et fins de trimestre.
Sortie : reports/v3/gate2_fixings.json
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
from v3.event_studies.common import (  # noqa: E402
    CCYS,
    ccy_prices,
    last_biz_day_of_quarter,
    last_biz_days_of_month,
    load_closes_ends,
    local_utc_times,
    spread_for_ccy,
    window_stats,
)

FIXES = {
    "london_16": ("london", 16, 0),
    "frankfurt_16": ("berlin", 16, 0),
    "tokyo_0955": ("tokyo", 9, 55),
}
WINDOWS = {"pre_2h": (-2, 0), "pre_1h": (-1, 0), "post_1h": (0, 1), "post_2h": (0, 2), "post_4h": (0, 4)}


def main() -> int:
    cl, sp = load_closes_ends()
    ccy = ccy_prices(cl)
    spc = spread_for_ccy(sp)
    dates = pd.DatetimeIndex(cl.index.normalize().unique()).sort_values()
    dates = dates[dates.day_of_week < 5]
    tom = last_biz_days_of_month(dates)
    qe = last_biz_day_of_quarter(dates)
    out: dict = {"fixes": {}, "subsets": {"tom": {}, "qe": {}}}
    for fname, (tz, hh, mm) in FIXES.items():
        fixT = pd.DatetimeIndex([local_utc_times(d, tz, hh, mm) for d in dates])
        yrs = np.asarray(dates.year)
        out["fixes"][fname] = {}
        for c in CCYS:
            out["fixes"][fname][c] = {}
            for wname, (a, b) in WINDOWS.items():
                T1 = fixT + pd.Timedelta(hours=a)
                T2 = fixT + pd.Timedelta(hours=b)
                g, cc = window_stats(ccy[c], spc[c], T1, T2)
                n = int(np.isfinite(g).sum())
                if n < 50:
                    out["fixes"][fname][c][wname] = {"n": n}
                    continue
                st = stats_block(g, cc, yrs)
                st["n_events_total"] = len(dates)
                out["fixes"][fname][c][wname] = st
        # sous-échantillons (TOM / QE) pour les fenêtres clés
        for sname, mset in (("tom", tom), ("qe", qe)):
            m = np.array([d in mset for d in dates])
            out["subsets"][sname][fname] = {}
            for c in CCYS:
                out["subsets"][sname][fname][c] = {}
                for wname in ("pre_1h", "post_1h", "post_2h", "post_4h"):
                    a, b = WINDOWS[wname]
                    T1 = fixT + pd.Timedelta(hours=a)
                    T2 = fixT + pd.Timedelta(hours=b)
                    g, cc = window_stats(ccy[c], spc[c], T1[m], T2[m])
                    st = stats_block(g, cc, yrs[m])
                    out["subsets"][sname][fname][c][wname] = st
        print(fname, "done", flush=True)

    # --- résumé lisible (net, t) pour impressions rapides
    lines = []
    for fname in FIXES:
        for c in CCYS:
            for wname in WINDOWS:
                st = out["fixes"][fname][c][wname]
                if "n" in st and st.get("n", 0) > 50:
                    lines.append(
                        f"{fname:12s} {c:4s} {wname:8s} n={st['n']:5d} gross={st['gross_bps']:6.2f} "
                        f"net={st['net_bps']:6.2f} t_g={st['t_gross']:5.2f} t_n={st['t_net']:5.2f} "
                        f"t2={st['t_net2']:5.2f} hit={st['hit_net']:.2f}"
                    )
    (ROOT / "reports" / "v3" / "gate2_fixings.txt").write_text("\n".join(lines), encoding="utf-8")
    save_json("gate2_fixings.json", out)
    print("\n".join(lines[:30]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
