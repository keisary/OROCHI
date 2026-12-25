"""OROCHI v3 — PORTE 2, étude 3 : asymétrie session domestique vs session étrangère (Ranaldo / Breedon-Ranaldo).

Pour 7 devises (vs USD) : rendement moyen & volatilité pendant la session domestique vs hors session,
et autocorrélation (momentum vs mean-reversion) horaire intra-session vs hors session.
Sortie : reports/v3/gate2_asymmetry.json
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
from v3.event_studies.common import ccy_prices, load_closes_ends  # noqa: E402

SESSIONS = {
    "EUR": ("berlin", 8, 17),
    "GBP": ("london", 8, 17),
    "AUD": ("sydney", 8, 17),
    "NZD": ("auckland", 8, 17),
    "JPY": ("tokyo", 9, 17),
    "CHF": ("zurich", 8, 17),
    "CAD": ("toronto", 8, 17),
    "USD": ("ny", 8, 17),
}


def wide_local(s: pd.Series, tz_name: str) -> pd.DataFrame:
    idx = pd.DatetimeIndex(s.index).tz_localize("UTC").tz_convert(TZ[tz_name])
    d = pd.DatetimeIndex(idx.date)
    df = pd.DataFrame({"d": d, "h": idx.hour.to_numpy(), "v": s.to_numpy()})
    return df.pivot_table(index="d", columns="h", values="v", aggfunc="last")


def main() -> int:
    cl, _ = load_closes_ends()
    ccy = ccy_prices(cl)
    out: dict = {}
    for c, (tz, h0, h1) in SESSIONS.items():
        cw = wide_local(ccy[c], tz)
        if h0 not in cw.columns or h1 not in cw.columns:
            out[c] = {"error": "heures manquantes"}
            continue
        r_dom = cw[h1] / cw[h0] - 1.0
        r_for = cw[h0].shift(-1) / cw[h1] - 1.0
        yrs = np.asarray(cw.index.year)
        st_dom = stats_block(r_dom.to_numpy() * 1e4, np.zeros(len(r_dom)), yrs)
        st_for = stats_block(r_for.to_numpy() * 1e4, np.zeros(len(r_for)), yrs)
        # autocorrélation horaire intra-session vs hors session
        long = cw.stack().rename("v").reset_index()
        long.columns = ["d", "h", "v"]
        long = long.sort_values(["d", "h"]).reset_index(drop=True)
        r = long["v"] / long["v"].shift(1) - 1.0
        consecutive = (long["d"] == long["d"].shift(1)) & (long["h"] == long["h"].shift(1) + 1)
        r = r.where(consecutive)
        inside = long["h"].between(h0, h1) & long["h"].shift(1).between(h0, h1)
        outside = (~long["h"].between(h0, h1)) & (~long["h"].shift(1).between(h0, h1))
        ac_dom = float(r[inside].corr(r[inside].shift(1)))
        ac_for = float(r[outside].corr(r[outside].shift(1)))
        out[c] = {
            "tz": tz,
            "session_local": [h0, h1],
            "n_days": len(cw),
            "dom_mean_bps": st_dom.get("gross_bps"),
            "dom_t": st_dom.get("t_gross"),
            "dom_std_bps": float(np.nanstd(r_dom.to_numpy() * 1e4)),
            "for_mean_bps": st_for.get("gross_bps"),
            "for_t": st_for.get("t_gross"),
            "for_std_bps": float(np.nanstd(r_for.to_numpy() * 1e4)),
            "ac1_dom": ac_dom,
            "ac1_for": ac_for,
            "dom_years": st_dom.get("years", {}).get("n_pos_years"),
        }
        print(
            f"{c:4s} dom {st_dom.get('gross_bps', float('nan')):6.2f} (t {st_dom.get('t_gross', float('nan')):5.2f}) "
            f"for {st_for.get('gross_bps', float('nan')):6.2f} (t {st_for.get('t_gross', float('nan')):5.2f}) "
            f"ac1 dom {ac_dom:+.3f} for {ac_for:+.3f}",
            flush=True,
        )
    save_json("gate2_asymmetry.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
