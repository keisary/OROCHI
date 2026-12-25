"""OROCHI v3 — PORTE 2, étude 4 : lead-lag cross-asset intraday (1h → 1h/2h/4h) + ouvertures US→EU/JP.

Sortie : reports/v3/gate2_leadlag.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import save_json  # noqa: E402
from v3.event_studies.common import load_closes_ends  # noqa: E402
from v3.event_studies.study_itsm import local_hour_wide  # noqa: E402

SOURCES = ["USA500.IDX-USD", "USATECH.IDX-USD", "XAUUSD", "BRENT.CMD-USD", "LIGHT.CMD-USD", "COPPER.CMD-USD"]
TARGETS = ["AUDJPY", "USDCAD", "USDJPY", "EURUSD", "GBPUSD", "DEU.IDX-EUR", "JPN.IDX-JPY"]


def corr_by_year(a: pd.Series, b: pd.Series) -> dict:
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(df) < 200:
        return {"n": len(df)}
    r = float(df["a"].corr(df["b"]))
    n = len(df)
    t = r * np.sqrt((n - 2) / max(1e-12, 1 - r * r))
    yrs = {}
    for y in range(2015, 2022):
        g = df[df.index.year == y]
        if len(g) > 100:
            yrs[f"{y}"] = round(float(g["a"].corr(g["b"])), 4)
    pos = sum(1 for v in yrs.values() if np.sign(v) == np.sign(r))
    return {
        "n": int(n),
        "corr": round(r, 4),
        "t": round(float(t), 2),
        "by_year": yrs,
        "n_sign_years": int(pos),
        "n_years": len(yrs),
        "stable": pos >= max(5, len(yrs) - 1),
    }


def main() -> int:
    cl, _ = load_closes_ends()
    r = cl.pct_change(fill_method=None)
    out: dict = {"lags": {}, "us_to_next_open": {}}
    for k in (1, 2, 4):
        out["lags"][str(k)] = {}
        for s in SOURCES:
            for t in TARGETS:
                a = r[s]
                b = r[t].shift(-k)  # rendement de la cible à t+k
                out["lags"][str(k)][f"{s}->{t}"] = corr_by_year(a, b)
        top = sorted(
            (
                (v.get("corr", 0), kk, v.get("t", 0), v.get("n_sign_years", 0), v.get("n_years", 0))
                for kk, v in out["lags"][str(k)].items()
            ),
            key=lambda x: -abs(x[0]),
        )[:6]
        print("lag", k, [(round(c, 3), kk, tt, f"{sy}/{ny}") for c, kk, tt, sy, ny in top], flush=True)

    # --- US session → open Europe / Asie (jour suivant)
    us = local_hour_wide(cl["USA500.IDX-USD"], "ny")
    eu = local_hour_wide(cl["DEU.IDX-EUR"], "berlin")
    jp = local_hour_wide(cl["JPN.IDX-JPY"], "tokyo")
    r_us = us[16] / us[10] - 1.0
    r_eu_open = eu[10] / eu[8] - 1.0
    r_jp_open = jp[10] / jp[8] - 1.0
    df = pd.concat({"us": r_us, "eu": r_eu_open, "jp": r_jp_open}, axis=1).sort_index()
    nxt = df[["eu", "jp"]].shift(-1)
    for col, nm in (("eu", "DEU.IDX-EUR"), ("jp", "JPN.IDX-JPY")):
        out["us_to_next_open"][nm] = corr_by_year(df["us"], nxt[col])
        # même jour (référence)
        out["us_to_next_open"][nm + "_same_day"] = corr_by_year(df["us"], df[col])
    print("us→next:", {k: (v.get("corr"), v.get("t")) for k, v in out["us_to_next_open"].items()})
    save_json("gate2_leadlag.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
