"""OROCHI v3 — PORTE 4.0 : assainissement (réconciliation CAD TOM, test du signe inversé EUR asymétrie).

Sorties : reports/v3/gate4_assainissement.json, data/v3/labels_asym_eur_signflip.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import V3_DATA, nw_tstat, save_json, stats_block  # noqa: E402
from v3.event_studies.common import load_closes_ends, local_utc_times  # noqa: E402
from v3.event_studies.study_itsm import local_hour_wide  # noqa: E402


def sharpe_ann(net_bps: np.ndarray, events_per_year: float) -> float:
    x = np.asarray(net_bps, float)
    x = x[np.isfinite(x)]
    if len(x) < 10 or x.std() == 0:
        return float("nan")
    return float(x.mean() / x.std() * np.sqrt(events_per_year))


def max_drawdown(net_bps: np.ndarray) -> float:
    """MaxDD (en bps) du cumul des rendements nets (équité additive)."""
    x = np.asarray(net_bps, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    eq = np.cumsum(x)
    peak = np.maximum.accumulate(eq)
    return float((eq - peak).min())


def annual_stats(g: np.ndarray, c: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    """Table annuelle : n, brut, coût, net, t net, part net>0."""
    yrs = pd.DatetimeIndex(dates).year.to_numpy()
    out = {}
    for y in sorted(set(yrs.tolist())):
        m = yrs == y
        gg, cc = g[m], c[m]
        ok = np.isfinite(gg) & np.isfinite(cc)
        gg, cc = gg[ok], cc[ok]
        if len(gg) < 5:
            continue
        net = gg - cc
        out[int(y)] = {
            "n": len(net),
            "gross_bps": round(float(gg.mean()), 3),
            "cost_bps": round(float(cc.mean()), 3),
            "net_bps": round(float(net.mean()), 3),
            "t_net": round(float(nw_tstat(net, 1)), 2),
            "hit_net": round(float((net > 0).mean()), 3),
        }
    return out


def part_a_cad_tom() -> dict:
    d = pd.read_parquet(V3_DATA / "labels_fixing_cad_tom_post4h.parquet")
    g = d["gross_ret_bps"].to_numpy(float)
    c = d["cost_bps_exact"].to_numpy(float)
    net = d["net_ret_bps"].to_numpy(float)
    net2 = d["net_stress2_bps"].to_numpy(float)
    out = {
        "n": len(d),
        "mean_gross_bps": float(np.mean(g)),
        "median_gross_bps": float(np.median(g)),
        "mean_cost_bps": float(np.mean(c)),
        "median_cost_bps": float(np.median(c)),
        "mean_net_bps": float(np.mean(net)),
        "median_net_bps": float(np.median(net)),
        "mean_net_stress2_bps": float(np.mean(net2)),
        "t_gross_nw1": float(nw_tstat(g, 1)),
        "t_net_nw1": float(nw_tstat(net, 1)),
        "t_net_stress2_nw1": float(nw_tstat(net2, 1)),
        "win_rate_net": float((net > 0).mean()),
        "win_rate_gross": float((g > 0).mean()),
        "sharpe_ann_36": sharpe_ann(net, 36.0),
        "maxdd_bps": max_drawdown(net),
        "years": annual_stats(g, c, pd.DatetimeIndex(d["date"])),
        "reconciliation": {
            "stress2_formula": "mean(gross) - 2*mean(cost) = 4.6366 - 2*1.7592 = 1.1182",
            "table_error": "le tableau de synthèse de la Porte 2 affichait -0,54 (erreur de transcription) ; "
            "la valeur exacte du parquet et du JSON gate2_fixings (net_stress2_bps=1.1182) est +1,12",
            "recomputed_check": float(np.mean(g) - 2 * np.mean(c)),
        },
    }
    # sanity of formula vs stored
    assert abs((np.mean(g) - 2 * np.mean(c)) - np.mean(net2)) < 1e-9
    return out


def part_b_eur_asym() -> dict:
    cl, sp = load_closes_ends()
    eu = local_hour_wide(cl["EURUSD"], "berlin")
    se = local_hour_wide(sp["EURUSD"], "berlin")
    dates = pd.DatetimeIndex(eu.index)
    P8, P17 = eu[8], eu[17]
    Pn8 = eu[8].shift(-1)
    s8, s17, sn8 = se[8], se[17], se[8].shift(-1)
    with np.errstate(invalid="ignore"):
        short_dom = -(P17 / P8 - 1.0) * 1e4
        long_for = (Pn8 / P17 - 1.0) * 1e4
    comb = short_dom + long_for
    cost_short = 0.5 * (s8 + s17) + 1.0
    cost_long = 0.5 * (s17 + sn8) + 1.0
    cost_comb = cost_short + cost_long
    years = np.asarray(dates.year)
    out: dict = {}
    for nm, gg, cc in (
        ("short_dom", short_dom, cost_short),
        ("long_for", long_for, cost_long),
        ("combined", comb, cost_comb),
    ):
        g = gg.to_numpy(float)
        c = cc.to_numpy(float)
        st = stats_block(g, c, years)
        netv = g - c
        ok = np.isfinite(netv)
        out[nm] = {
            **{k: v for k, v in st.items() if k != "years"},
            "years_detail": annual_stats(g, c, dates),
            "years_sign": st.get("years"),
            "sharpe_ann": sharpe_ann(netv[ok], 252.0),
            "maxdd_bps": max_drawdown(netv[ok]),
            "hit_net": float(np.mean(netv[ok] > 0)),
        }
    # buy & hold EURUSD (closes 17:00 Berlin, daily) + B&H total
    bh = (P17 / P17.shift(1) - 1.0) * 1e4
    bhv = bh.to_numpy(float)
    ok = np.isfinite(bhv)
    out["buy_hold_daily"] = {
        "n": int(ok.sum()),
        "mean_bps": float(np.nanmean(bhv)),
        "std_bps": float(np.nanstd(bhv)),
        "sharpe_ann": sharpe_ann(bhv[ok], 252.0),
        "maxdd_bps": max_drawdown(bhv[ok]),
        "cum_bps": float(np.nansum(bhv)),
        "hit": float(np.nanmean(bhv > 0)),
    }
    # parquet de labels pour le test unitaire
    lab = pd.DataFrame(
        {
            "date": dates,
            "entry_short_utc": pd.DatetimeIndex([local_utc_times(pd.Timestamp(d), "berlin", 8, 0) for d in dates]),
            "exit_short_utc": pd.DatetimeIndex([local_utc_times(pd.Timestamp(d), "berlin", 17, 0) for d in dates]),
            "gross_short_dom_bps": short_dom.to_numpy(),
            "cost_short_dom_bps": cost_short.to_numpy(),
            "gross_long_for_bps": long_for.to_numpy(),
            "cost_long_for_bps": cost_long.to_numpy(),
            "gross_comb_bps": comb.to_numpy(),
            "cost_comb_bps": cost_comb.to_numpy(),
            "net_comb_bps": (comb - cost_comb).to_numpy(),
            "net_stress2_comb_bps": (comb - 2.0 * cost_comb).to_numpy(),
        }
    )
    lab = lab[np.isfinite(lab["gross_comb_bps"]) & np.isfinite(lab["cost_comb_bps"])].reset_index(drop=True)
    lab["beats_cost_comb"] = (lab["net_comb_bps"] > 0).astype("int8")
    lab.to_parquet(V3_DATA / "labels_asym_eur_signflip.parquet", index=False)
    out["_labels_rows"] = len(lab)
    return out


def main() -> int:
    out = {"cad_tom": part_a_cad_tom(), "eur_asym": part_b_eur_asym()}
    save_json("gate4_assainissement.json", out)
    a = out["cad_tom"]
    print(
        "CAD TOM: n",
        a["n"],
        "gross",
        round(a["mean_gross_bps"], 3),
        "cost",
        round(a["mean_cost_bps"], 3),
        "net",
        round(a["mean_net_bps"], 3),
        "stress2",
        round(a["mean_net_stress2_bps"], 3),
        "t_net",
        round(a["t_net_nw1"], 2),
        "win",
        round(a["win_rate_net"], 3),
    )
    for k in ("short_dom", "long_for", "combined"):
        b = out["eur_asym"][k]
        print(
            f"EUR {k:10s} n={b['n']} gross={b['gross_bps']:6.2f} cost={b['cost_bps']:5.2f} net={b['net_bps']:6.2f} "
            f"t_net={b['t_net']:5.2f} stress2={b['net_stress2_bps']:7.2f} sharpe={b['sharpe_ann']:5.2f} "
            f"maxdd={b['maxdd_bps']:.0f} yrs+ {b['years_sign']['n_pos_years']}/{b['years_sign']['n_years']}"
        )
    print("B&H", out["eur_asym"]["buy_hold_daily"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
