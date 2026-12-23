#!/usr/bin/env python
"""A2 — Le Porteur : evaluation OOS des essais pre-enregistres (v2 deep).

Usage (depuis la racine du worktree) :
    "$PY" -m approaches.a2_porteur.run --out reports/A2.json
    "$PY" approaches/a2_porteur/run.py --out reports/A2.json

Lit ``approaches/a2_porteur/trials.jsonl`` (chaine de hash verifiee), rejoue chaque
essai pre-enregistre sur le panel de developpement (ts <= 2026-05-31), et ecrit
``reports/A2.json``. Les essais v0 (A2-E01..E14) sont rejoues avec la convention du
moteur (w_t . f_t) pour etre reproductibles a l'identique ; les essais deep
(A2-E15+) utilisent la convention realiste w_t . f_{t+1}. Le verdict ne porte que
sur les essais deep. Aucun essai n'est ajoute ici : le pre-enregistrement se fait
avec ``preregister.py`` / ``preregister_v2.py`` AVANT toute evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a2_porteur.src.data import (  # noqa: E402
    DEFAULT_STORE, PROTO, eligibility, load_panel, oos_mask, pivot, truncate_development,
)
from approaches.a2_porteur.src.evaluate import (  # noqa: E402
    BASE_COST, check_thresholds, evaluate_variant,
)
from approaches.a2_porteur.src.nested import default_grid, nested_walkforward  # noqa: E402
from approaches.a2_porteur.src.pipeline import build_weights  # noqa: E402
from socle.backtest.metrics import pbo_cscv, sharpe  # noqa: E402
from socle.registry.trials import count_trials, load_chain, verify_chain  # noqa: E402

DEFAULT_TRIALS = ROOT / "approaches" / "a2_porteur" / "trials.jsonl"
PRIMARY_ID = "A2-E27"
SUBPERIODS = (("2020-09", "2022-06"), ("2022-07", "2024-06"), ("2024-07", "2026-05"))


def decompose(w: pd.DataFrame, closes: pd.DataFrame, funding_billed: pd.DataFrame,
              mask: np.ndarray, cost=BASE_COST) -> dict:
    """Decomposition gross / frais / funding et Sharpe par annee OOS (diagnostic)."""
    w = w.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w * rets).sum(axis=1)
    dW = w.diff()
    if len(dW):
        dW.iloc[0] = w.iloc[0]
    fees = cost.trade_cost(dW.abs().sum(axis=1))
    fund = (w * funding_billed.reindex(index=closes.index, columns=closes.columns)
            .fillna(0.0).astype(float)).sum(axis=1)
    net = (gross - fees - fund).fillna(0.0)
    m = np.asarray(mask, dtype=bool)
    yearly = {}
    for yr, grp in net[m].groupby(net[m].index.year):
        yearly[str(int(yr))] = {"n": int(len(grp)), "sharpe": float(sharpe(grp)),
                                "total_return": float((1.0 + grp).prod() - 1.0)}
    sub = {}
    idx = net.index
    for a, b in SUBPERIODS:
        lo = pd.Timestamp(a + "-01", tz="UTC")
        hi = pd.Timestamp(b + "-28", tz="UTC") + pd.Timedelta(days=3)
        sel = m & (idx >= lo) & (idx <= hi)
        r = net[sel]
        sub[f"{a}->{b}"] = {
            "n": int(len(r)),
            "sharpe": float(sharpe(r)) if len(r) > 2 else 0.0,
            "total_return": float((1.0 + r).prod() - 1.0) if len(r) else 0.0,
            "positive": bool(sharpe(r) > 0) if len(r) > 2 else False,
        }
    rr = net[m]
    eq = (1.0 + rr).cumprod()
    dd = eq / eq.cummax() - 1.0
    return {
        "sum_gross": float(gross[m].sum()), "sum_fees": float(fees[m].sum()),
        "sum_funding": float(fund[m].sum()), "sum_net": float(net[m].sum()),
        "annual_gross": float(gross[m].mean() * 365.0),
        "annual_fees": float(fees[m].mean() * 365.0),
        "annual_funding": float(fund[m].mean() * 365.0),
        "annual_net": float(net[m].mean() * 365.0),
        "vol_ann": float(rr.std() * np.sqrt(365.0)),
        "skew": float(rr.skew()), "kurt": float(rr.kurt()),
        "worst_day": float(rr.min()), "best_day": float(rr.max()),
        "max_drawdown": float(min(0.0, dd.min())),
        "yearly": yearly, "subperiods": sub,
    }


def _entry_phase(e: dict) -> str:
    return str(e.get("phase", "v0"))


def _weights_for_entry(e: dict, funding: pd.DataFrame, closes: pd.DataFrame,
                       elig: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list | None]:
    p = dict(e.get("params", {}))
    if p.get("protocol") == "nested":
        grid = p.get("grid")
        if not grid:
            grid = default_grid(full=bool(p.get("grid_full", True)))
        w, journal = nested_walkforward(funding, closes, elig, grid=grid,
                                        lag=int(p.get("lag_funding", 0)),
                                        train=int(p.get("train", PROTO["train"])),
                                        test=int(p.get("test", PROTO["test"])),
                                        embargo=int(p.get("embargo", PROTO["embargo"])),
                                        selection_days=int(p.get("selection_days", 180)))
        return w, funding.shift(-1), journal
    w, billed = build_weights(p, funding, closes, elig)
    return w, billed, None


def run(store_root: str = DEFAULT_STORE, trials_path: Path = DEFAULT_TRIALS,
        out_path: Path | None = None) -> dict:
    if not verify_chain(trials_path):
        raise SystemExit(f"chaine d'essais invalide: {trials_path}")
    entries = load_chain(trials_path).get("entries", [])
    n_trials = count_trials(trials_path)
    if not entries:
        raise SystemExit("aucun essai pre-enregistre — lancer preregister.py d'abord")

    panel = truncate_development(load_panel(store_root))
    dates = pd.to_datetime(sorted(panel["ts"].unique()), utc=True)
    closes = pivot(panel, "close")
    funding = pivot(panel, "funding")
    elig = eligibility(panel).reindex(index=closes.index, columns=closes.columns).fillna(False)
    mask = oos_mask(len(dates))
    if mask.sum() == 0:
        raise SystemExit("masque OOS vide")

    rows: list[dict] = []
    cash: dict[str, dict] = {}
    deep_returns: dict[str, pd.Series] = {}
    for e in entries:
        p = dict(e.get("params", {}))
        phase = _entry_phase(e)
        w, billed, journal = _weights_for_entry(e, funding, closes, elig)
        m = evaluate_variant(w, closes, billed, mask, n_trials)
        chk = check_thresholds(m)
        conv = "next" if phase in ("deep", "nested") or p.get("funding_convention") == "next" else "same"
        cash[e["id"]] = {"w": w, "billed": billed, "conv": conv, "journal": journal}
        if phase in ("deep", "nested"):
            deep_returns[e["id"]] = m["returns"]
        params_out = {k: v for k, v in p.items() if k != "grid"}
        if "grid" in p:
            params_out["grid_size"] = len(p["grid"]) if p["grid"] else len(default_grid(
                full=bool(p.get("grid_full", True))))
        rows.append({
            "id": e["id"], "phase": phase, "famille": e.get("famille", ""),
            "convention": "w_t.f_{t+1}" if conv == "next" else "w_t.f_t",
            "params": params_out,
            "n_periods": m["n_periods"], "sharpe": m["sharpe"], "t_stat": m["t_stat"],
            "dsr": m["dsr"], "max_drawdown": m["max_drawdown"],
            "total_return": m["total_return"], "turnover": m["turnover"],
            "sharpe_x1_5": m["sharpe_x1.5"], "sharpe_x2": m["sharpe_x2"],
            "t_x2": m["t_x2"], "pass": chk["pass"], "checks": chk["checks"],
            "nested_journal": journal if journal is not None else None,
        })

    deep_rows = [r for r in rows if r["phase"] in ("deep", "nested")]
    pool0 = deep_rows if deep_rows else rows
    passing = [r for r in pool0 if r["pass"]]
    pool = passing if passing else pool0
    champ = max(pool, key=lambda r: (r["sharpe"], r["t_stat"]))
    verdict = "GO" if passing else "NO-GO"

    try:
        mat = pd.DataFrame(deep_returns)
        pbo = float(pbo_cscv(mat.to_numpy(), n_splits=10)) if mat.shape[1] >= 2 else float("nan")
    except Exception:  # noqa: BLE001
        pbo = float("nan")

    # diagnostic du champion : decomposition + sous-periodes, dans sa convention
    c = cash[champ["id"]]
    diag = decompose(c["w"], closes, c["billed"], mask)
    w_champ = c["w"].reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    diag["avg_gross"] = float(w_champ.abs().sum(axis=1)[mask].mean())
    diag["avg_names_long"] = float((w_champ > 0).sum(axis=1)[mask].mean())
    diag["max_abs_weight"] = float(w_champ.abs().max().max())

    # le meme champion sous la convention du moteur (w_t . f_t), pour comparaison
    m_judge = evaluate_variant(c["w"], closes, funding, mask, n_trials)

    out = {
        "approach": "A2",
        "verdict": verdict,
        "n_trials": int(n_trials),
        "sharpe_oos": float(champ["sharpe"]),
        "t": float(champ["t_stat"]),
        "dsr": float(champ["dsr"]),
        "max_dd": float(champ["max_drawdown"]),
        "sharpe_x2": float(champ["sharpe_x2"]),
        "turnover": float(champ["turnover"]),
        "champion_id": champ["id"],
        "primary_id": PRIMARY_ID,
        "champion_phase": champ["phase"],
        "champion_convention": champ["convention"],
        "notes": (f"Deep v2 ; champion = {champ['id']} ({champ['famille']}) en convention "
                  f"{champ['convention']} ; OOS de developpement uniquement "
                  f"(<= 2026-05-31), hold-out exclu; n_trials={n_trials}; "
                  f"pass={len(passing)}/{len(deep_rows)} essais deep."),
        "protocol": {**PROTO, "cost": "taker 5 bps + slippage 1 bp", "stress_x2": True,
                     "dev_end": "2026-05-31", "holdout_excluded": ">= 2026-06-01",
                     "funding_convention": "w_t . f_{t+1} (realiste) pour les essais deep",
                     "n_trials_v0": int(sum(1 for r in rows if r["phase"] == "v0")),
                     "n_trials_deep": int(len(deep_rows))},
        "n_dates": int(len(dates)),
        "date_first": str(dates[0]),
        "date_last": str(dates[-1]),
        "n_oos_periods": int(mask.sum()),
        "pbo": None if not np.isfinite(pbo) else pbo,
        "champion_judge_convention": {
            "convention": "w_t.f_t (moteur)",
            "sharpe": float(m_judge["sharpe"]), "t_stat": float(m_judge["t_stat"]),
            "dsr": float(m_judge["dsr"]), "max_drawdown": float(m_judge["max_drawdown"]),
            "total_return": float(m_judge["total_return"]),
            "sharpe_x2": float(m_judge["sharpe_x2"]),
            "turnover": float(m_judge["turnover"]),
        },
        "champion_diagnostics": diag,
        "trials": rows,
    }

    if out_path is not None:
        out_path = Path(out_path)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A2 — Le Porteur : evaluation OOS (v2)")
    ap.add_argument("--store", default=DEFAULT_STORE, help="racine PanelStore (chemin absolu)")
    ap.add_argument("--trials", default=str(DEFAULT_TRIALS))
    ap.add_argument("--out", default="reports/A2.json")
    args = ap.parse_args(argv)

    out = run(args.store, Path(args.trials), Path(args.out))
    print(f"A2 — {out['verdict']} | champion {out['champion_id']} ({out['champion_convention']}) | "
          f"n_trials={out['n_trials']} | OOS {out['n_oos_periods']} j "
          f"({out['date_first'][:10]} -> {out['date_last'][:10]}) | PBO={out['pbo']}")
    print(f"{'id':8s} {'phase':6s} {'Sharpe':>7s} {'t':>6s} {'DSR':>6s} {'maxDD':>6s} "
          f"{'Shx2':>6s} {'turn':>6s} {'pass':>5s}")
    for r in out["trials"]:
        print(f"{r['id']:8s} {r['phase']:6s} {r['sharpe']:7.3f} {r['t_stat']:6.2f} "
              f"{r['dsr']:6.3f} {r['max_drawdown']:6.3f} {r['sharpe_x2']:6.3f} "
              f"{r['turnover']:6.3f} {str(r['pass']):>5s}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
