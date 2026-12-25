"""OROCHI v3 — PORTE 4.2 : walk-forward purgé annuel + régimes STRICTEMENT causaux (médianes du train).

Split expansif : train 2015-2017 → test 2018 ; … ; train 2015-2020 → test 2021.
Purge : train.exit_utc <= test_start − 1h.
Sortie : reports/v3/gate4_walkforward.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import V3_DATA, nw_tstat, save_json  # noqa: E402

TEST_YEARS = [2018, 2019, 2020, 2021]
FILTERS = [("vr5", "high"), ("vr5", "low"), ("pe4", "high"), ("pe4", "low"), ("hurst", "high"), ("hurst", "low")]
GATE2_RULE = {"cad_tom_post4h": ("pe4", "low"), "spill_eurusd_0916": ("vr5", "low")}


def sharpe_ann(net: np.ndarray, ev_per_year: float) -> float:
    x = np.asarray(net, float)
    x = x[np.isfinite(x)]
    if len(x) < 10 or x.std() == 0:
        return float("nan")
    return float(x.mean() / x.std() * np.sqrt(ev_per_year))


def maxdd(net: np.ndarray) -> float:
    x = np.asarray(net, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    eq = np.cumsum(x)
    return float((eq - np.maximum.accumulate(eq)).min())


def oos_metrics(df: pd.DataFrame) -> dict:
    g = df["gross_ret_bps"].to_numpy(float)
    c = df["cost_bps_exact"].to_numpy(float)
    net = g - c
    net2 = g - 2 * c
    yrs = pd.DatetimeIndex(df["date"]).year.to_numpy()
    years_pos = {}
    for y in TEST_YEARS:
        m = yrs == y
        if m.sum() >= 5:
            years_pos[int(y)] = {
                "n": int(m.sum()),
                "net_bps": round(float(net[m].mean()), 3),
                "gross": round(float(g[m].mean()), 3),
            }
    evpy = len(df) / max(1, len(years_pos))
    return {
        "n": len(df),
        "gross_bps": round(float(g.mean()), 3),
        "cost_bps": round(float(c.mean()), 3),
        "net_bps": round(float(net.mean()), 3),
        "net_stress2_bps": round(float(net2.mean()), 3),
        "t_net": round(float(nw_tstat(net, 1)), 2),
        "t_net2": round(float(nw_tstat(net2, 1)), 2),
        "hit_net": round(float((net > 0).mean()), 3),
        "sharpe_ann": round(sharpe_ann(net, evpy), 2),
        "maxdd_bps": round(maxdd(net), 1),
        "years": years_pos,
        "n_pos_years": sum(1 for v in years_pos.values() if v["net_bps"] > 0),
        "n_years": len(years_pos),
    }


def walkforward(df: pd.DataFrame, flt: tuple[str, str] | None) -> tuple[pd.DataFrame, dict]:
    """Retourne les lignes de test concaténées et les seuils par fold."""
    parts = []
    thr = {}
    for y in TEST_YEARS:
        t0 = pd.Timestamp(f"{y}-01-01")
        test = df[pd.DatetimeIndex(df["date"]).year == y]
        train = df[
            (pd.DatetimeIndex(df["date"]).year < y) & (pd.DatetimeIndex(df["exit_utc"]) <= t0 - pd.Timedelta(hours=1))
        ]
        if flt is not None:
            col, side = flt
            med = float(np.nanmedian(train[col].to_numpy(float)))
            thr[int(y)] = round(med, 5)
            v = test[col].to_numpy(float)
            keep = (v >= med) if side == "high" else (v < med)
            test = test[keep]
        parts.append(test)
    out = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0]
    return out, thr


def main() -> int:
    ev = pd.read_parquet(V3_DATA / "gate4_events.parquet")
    out: dict = {}
    for cand, gg in ev.groupby("candidate", observed=True):
        g = gg.sort_values("date").reset_index(drop=True)
        res = {"n_total": len(g)}
        tf, _ = walkforward(g, None)
        res["unfiltered"] = oos_metrics(tf)
        res["filters"] = {}
        for col, side in FILTERS:
            t2, thr = walkforward(g, (col, side))
            m = oos_metrics(t2)
            m["thresholds_by_year"] = thr
            res["filters"][f"{col}_{side}"] = m
        rule = GATE2_RULE.get(str(cand))
        if rule is not None:
            t2, thr = walkforward(g, rule)
            m = oos_metrics(t2)
            m["thresholds_by_year"] = thr
            m["rule"] = f"{rule[0]}_{rule[1]} (règle Porte 2)"
            res["gate2_rule"] = m
        out[str(cand)] = res
        u = res["unfiltered"]
        print(
            f"{cand:18s} OOS unfiltered: n={u['n']} gross={u['gross_bps']} net={u['net_bps']} "
            f"t_net={u['t_net']} s2={u['net_stress2_bps']} yrs+ {u['n_pos_years']}/{u['n_years']}",
            flush=True,
        )
        if rule is not None:
            m = res["gate2_rule"]
            print(
                f"{'':18s}   règle Porte 2 {rule}: n={m['n']} gross={m['gross_bps']} net={m['net_bps']} "
                f"t_net={m['t_net']} s2={m['net_stress2_bps']} yrs+ {m['n_pos_years']}/{m['n_years']}"
            )
        best = sorted(res["filters"].items(), key=lambda kv: -kv[1]["t_net"])[:2]
        for nm, m in best:
            print(
                f"{'':18s}   filtre {nm}: n={m['n']} net={m['net_bps']} t_net={m['t_net']} "
                f"yrs+ {m['n_pos_years']}/{m['n_years']}"
            )
    save_json("gate4_walkforward.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
