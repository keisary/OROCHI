"""OROCHI v3 — PORTE 4.4 : comptage honnête de N, BH-FDR, Deflated Sharpe Ratio, critères Go/No-Go.

Sortie : reports/v3/gate4_verdict.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import V3_DATA, V3_REPORTS, save_json  # noqa: E402


def count_gate2() -> dict:
    rep = ROOT / "reports" / "v3"
    c = {}
    fx = json.loads((rep / "gate2_fixings.json").read_text())
    c["fixings_main"] = sum(1 for f in fx["fixes"].values() for cc in f.values() for w in cc.values() if "t_gross" in w)
    c["fixings_subsets"] = sum(
        1
        for s in fx["subsets"].values()
        for f in s.values()
        for cc in f.values()
        for w in cc.values()
        if "t_gross" in w
    )
    itsm = json.loads((rep / "gate2_itsm.json").read_text())
    c["itsm"] = sum(
        1
        for v in itsm.values()
        if "error" not in v
        for s in ("first_hour", "since_prev_close")
        for t in ("last_hour", "last_2h")
        if "t_gross" in v.get(s, {}).get(t, {})
    )
    ll = json.loads((rep / "gate2_leadlag.json").read_text())
    c["leadlag"] = sum(len(v) for v in ll["lags"].values()) + len(ll["us_to_next_open"])
    asym = json.loads((rep / "gate2_asymmetry.json").read_text())
    c["asymmetry"] = len(asym)
    gat = json.loads((rep / "gate2_gating.json").read_text())
    c["gating"] = sum(
        1 for v in gat.values() if isinstance(v, dict) for s in v.values() if isinstance(s, dict) and "gross_bps" in s
    )
    c["total"] = sum(c.values())
    return c


def count_gate4() -> dict:
    rep = ROOT / "reports" / "v3"
    c = {}
    c["eur_asym_variants"] = 3
    sp = json.loads((rep / "gate4_spillover.json").read_text())
    c["spillover_variants"] = (
        sum(
            1
            for t in sp["targets"].values()
            for w in t["windows"].values()
            if "gross_bps" in w.get("sign", {}) or "gross_bps" in w.get("volz", {})
        )
        * 2
    )
    wf = json.loads((rep / "gate4_walkforward.json").read_text())
    c["walkforward"] = sum(
        (1 if "n" in v.get("unfiltered", {}) else 0) + sum(1 for f in v.get("filters", {}).values() if "n" in f)
        for v in wf.values()
    )
    md = json.loads((rep / "gate4_models.json").read_text())
    c["models"] = sum(
        1
        for v in md.values()
        if isinstance(v, dict)
        for m in ("M0", "M1_ridge", "M1_logistic", "M2_lgbm", "M3_garch")
        if "n_trades" in v.get(m, {}) and v[m]["n_trades"] > 0
    )
    c["total"] = sum(c.values())
    return c


def collect_sr_pool() -> tuple[list[float], list[tuple[str, float, float, int]]]:
    """Pool de (SR approx, t, n) sur tous les tests v3 (pour Var(SR) et BH)."""
    rep = ROOT / "reports" / "v3"
    pool = []
    tests = []
    fx = json.loads((rep / "gate2_fixings.json").read_text())
    for src in (fx["fixes"],):
        for f in src.values():
            for cc in f.values():
                for w in cc.values():
                    if "t_net" in w and "n" in w and w["n"] > 10:
                        pool.append(w["t_net"] / math.sqrt(w["n"]))
                        tests.append(("gate2_fixings", w["t_net"], w["n"]))
    for s in fx["subsets"].values():
        for f in s.values():
            for cc in f.values():
                for w in cc.values():
                    if "t_net" in w and "n" in w and w["n"] > 10:
                        pool.append(w["t_net"] / math.sqrt(w["n"]))
                        tests.append(("gate2_subsets", w["t_net"], w["n"]))
    itsm = json.loads((rep / "gate2_itsm.json").read_text())
    for v in itsm.values():
        if "error" in v:
            continue
        for s in ("first_hour", "since_prev_close"):
            for t in ("last_hour", "last_2h"):
                w = v.get(s, {}).get(t, {})
                if "t_net" in w and w.get("n", 0) > 10:
                    pool.append(w["t_net"] / math.sqrt(w["n"]))
                    tests.append(("gate2_itsm", w["t_net"], w["n"]))
    ll = json.loads((rep / "gate2_leadlag.json").read_text())
    for vv in ll["lags"].values():
        for w in vv.values():
            if "t" in w and w.get("n", 0) > 10:
                tests.append(("gate2_leadlag", w["t"], w["n"]))
    return pool, tests


def p_from_t(t: float, n: int) -> float:
    if n < 3 or not np.isfinite(t):
        return float("nan")
    return float(2 * st.t.sf(abs(t), df=n - 1))


def bh_fdr(tests: list[tuple[str, float, int]], alpha: float = 0.10) -> list[dict]:
    rows = []
    for name, t, n in tests:
        p = p_from_t(t, n)
        if np.isfinite(p):
            rows.append({"name": name, "t": t, "n": n, "p": p})
    rows.sort(key=lambda r: r["p"])
    m = len(rows)
    q = 1.0
    for i in range(m - 1, -1, -1):
        q = min(q, rows[i]["p"] * m / (i + 1))
        rows[i]["q_bh"] = q
        rows[i]["pass_fdr10"] = q <= alpha
    return rows


def dsr(sr: float, T: int, skew: float, kurt: float, n_trials: int, var_sr: float) -> dict:
    """Deflated Sharpe Ratio (Bailey & López de Prado 2014)."""
    e = math.e
    g = 0.5772156649
    z1 = st.norm.ppf(1 - 1 / n_trials)
    z2 = st.norm.ppf(1 - 1 / (n_trials * e))
    sr0 = math.sqrt(var_sr) * ((1 - g) * z1 + g * z2)
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr**2))
    z = (sr - sr0) * math.sqrt(max(T - 1, 1)) / denom
    return {"sr": sr, "sr0": sr0, "dsr": float(st.norm.cdf(z)), "n_trials": n_trials, "var_sr": var_sr}


def main() -> int:
    c2 = count_gate2()
    c4 = count_gate4()
    n_total = c2["total"] + c4["total"]
    pool, tests2 = collect_sr_pool()
    var_sr = float(np.var(pool)) if len(pool) > 5 else 0.01

    ev = pd.read_parquet(V3_DATA / "gate4_events.parquet")
    wf = json.loads((V3_REPORTS / "gate4_walkforward.json").read_text())
    md = json.loads((V3_REPORTS / "gate4_models.json").read_text())

    # pool SR sur les tests gate4 (wf unfiltered + filtres + models) pour BH
    tests4 = []
    for cand, v in wf.items():
        u = v.get("unfiltered", {})
        if "t_net" in u:
            tests4.append((f"wf:{cand}:unfiltered", u["t_net"], u["n"]))
        for fn, f in v.get("filters", {}).items():
            if "t_net" in f:
                tests4.append((f"wf:{cand}:{fn}", f["t_net"], f["n"]))
        if "gate2_rule" in v and "t_net" in v["gate2_rule"]:
            tests4.append((f"wf:{cand}:gate2rule", v["gate2_rule"]["t_net"], v["gate2_rule"]["n"]))
    for cand, v in md.items():
        if not isinstance(v, dict) or "M0" not in v:
            continue
        for m in ("M0", "M1_ridge", "M1_logistic", "M2_lgbm", "M3_garch"):
            x = v.get(m, {})
            if x.get("n_trades", 0) > 10:
                tests4.append((f"model:{cand}:{m}", x["t_net"], x["n_trades"]))
    bh4 = bh_fdr(tests4, 0.10)
    bh_all = bh_fdr([(f"g2:{n}", t, nn) for n, t, nn in tests2] + tests4, 0.10)

    # DSR pour les meilleurs candidats OOS (séries de net par trade)
    def series(name: str) -> np.ndarray:
        cand, _, rest = name.partition(":")
        g = ev[ev["candidate"] == cand].sort_values("date")
        if rest.startswith("M0") or rest.startswith("unfiltered"):
            return (g["gross_ret_bps"] - g["cost_bps_exact"]).dropna().to_numpy(float)
        return np.array([])

    def dsr_from_net(net_bps: np.ndarray) -> dict:
        x = np.asarray(net_bps, float) / 1e4
        x = x[np.isfinite(x)]
        if len(x) < 20 or x.std() == 0:
            return {"dsr": None}
        sr = float(x.mean() / x.std())
        return dsr(sr, len(x), float(st.skew(x)), float(st.kurtosis(x, fisher=False)), n_total, var_sr)

    dsrs = {}
    for cand in ("cad_tom_post4h", "eur_asym_comb", "spill_eurusd_0916"):
        g = ev[ev["candidate"] == cand]
        net = (g["gross_ret_bps"] - g["cost_bps_exact"]).to_numpy(float)
        dsrs[cand] = dsr_from_net(net)

    # critères Go/No-Go (sur OOS 2018–2021 WF)
    crit = {}
    for cand, label, stt in (
        ("cad_tom_post4h", "M0 unfiltered", wf["cad_tom_post4h"]["unfiltered"]),
        ("eur_asym_comb", "M0 unfiltered", wf["eur_asym_comb"]["unfiltered"]),
        ("spill_eurusd_0916", "M0 unfiltered", wf["spill_eurusd_0916"]["unfiltered"]),
        ("chf_pre2h", "M0 unfiltered", wf["chf_pre2h"]["unfiltered"]),
        ("eur_post4h", "M0 unfiltered", wf["eur_post4h"]["unfiltered"]),
    ):
        d = dsrs.get(cand, {}).get("dsr")
        crit[f"{cand}"] = {
            "label": label,
            "net_oos": stt["net_bps"],
            "t_net": stt["t_net"],
            "stress2": stt["net_stress2_bps"],
            "years_pos": f"{stt['n_pos_years']}/{stt['n_years']}",
            "dsr": None if d is None else round(float(d), 3),
            "crit_net_t2": bool(stt["net_bps"] > 0 and stt["t_net"] >= 2.0),
            "crit_stress2": bool(stt["net_stress2_bps"] > 0),
            "crit_years34": bool(stt["n_pos_years"] >= 3),
            "crit_multi": bool(d is not None and d >= 0.90),
        }
    out = {
        "N_gate2": c2,
        "N_gate4": c4,
        "N_total": n_total,
        "var_sr_pool": var_sr,
        "bh_gate4_top": bh4[:12],
        "bh_gate4_min_q": min((r["q_bh"] for r in bh4), default=None),
        "bh_gate4_n_pass_fdr10": sum(1 for r in bh4 if r["pass_fdr10"]),
        "bh_all_n_pass_fdr10": sum(1 for r in bh_all if r["pass_fdr10"]),
        "dsr": {
            k: {kk: (round(float(vv), 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
            for k, v in dsrs.items()
        },
        "criteria": crit,
    }
    save_json("gate4_verdict.json", out)
    print("N2", c2, "N4", c4, "N_total", n_total, "var_sr", round(var_sr, 4))
    print("BH gate4 top:")
    for r in bh4[:8]:
        print("  ", r["name"], "t", r["t"], "n", r["n"], "p", round(r["p"], 4), "q", round(r["q_bh"], 4))
    print("DSR:", json.dumps(out["dsr"]))
    print("crit:", json.dumps(out["criteria"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
