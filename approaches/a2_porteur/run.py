#!/usr/bin/env python
"""A2 — Le Porteur : evaluation OOS des variantes pre-enregistrees.

Usage (depuis la racine du worktree) :
    "$PY" -m approaches.a2_porteur.run --out reports/A2.json
    "$PY" approaches/a2_porteur/run.py --out reports/A2.json

Lit ``approaches/a2_porteur/trials.jsonl`` (chaine de hash verifiee), rejoue
chaque variante pre-enregistree sur le panel de developpement (ts <= 2026-05-31),
et ecrit ``reports/A2.json``. Aucun essai n'est ajoute ici : le pre-enregistrement
se fait avec ``preregister.py`` AVANT toute evaluation.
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
from approaches.a2_porteur.src.signals import strategy_weights  # noqa: E402
from socle.backtest.metrics import pbo_cscv, sharpe  # noqa: E402
from socle.registry.trials import count_trials, load_chain, verify_chain  # noqa: E402

DEFAULT_TRIALS = ROOT / "approaches" / "a2_porteur" / "trials.jsonl"
PRIMARY_ID = "A2-E12"


def decompose(w: pd.DataFrame, closes: pd.DataFrame, funding_w: pd.DataFrame,
              mask: np.ndarray, cost=BASE_COST) -> dict:
    """Decomposition gross / frais / funding et Sharpe par annee OOS (diagnostic)."""
    w = w.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w * rets).sum(axis=1)
    dW = w.diff()
    if len(dW):
        dW.iloc[0] = w.iloc[0]
    fees = cost.trade_cost(dW.abs().sum(axis=1))
    fund = (w * funding_w.reindex(index=closes.index, columns=closes.columns).fillna(0.0)).sum(axis=1)
    net = (gross - fees - fund).fillna(0.0)
    m = np.asarray(mask, dtype=bool)
    yearly = {}
    for yr, grp in net[m].groupby(net[m].index.year):
        yearly[str(int(yr))] = {"n": int(len(grp)), "sharpe": float(sharpe(grp)),
                                "total_return": float((1.0 + grp).prod() - 1.0)}
    return {"sum_gross": float(gross[m].sum()), "sum_fees": float(fees[m].sum()),
            "sum_funding": float(fund[m].sum()), "sum_net": float(net[m].sum()),
            "yearly": yearly}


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
    funding_w = pivot(panel, "funding")
    elig = eligibility(panel).reindex(index=closes.index, columns=closes.columns).fillna(False)
    mask = oos_mask(len(dates))
    if mask.sum() == 0:
        raise SystemExit("masque OOS vide")

    rows: list[dict] = []
    returns_by_id: dict[str, pd.Series] = {}
    for e in entries:
        p = dict(e.get("params", {}))
        w = strategy_weights(
            funding_w, closes, elig,
            window=int(p.get("window", 7)),
            lag=int(p.get("lag_funding", 1)),
            residualize=bool(p.get("residualize", False)),
            mom_lookback=int(p.get("mom_lookback", 30)),
            exclude_abs=p.get("exclude_abs"),
            threshold=p.get("threshold"),
            scheme=str(p.get("scheme", "z")),
            quantile=float(p.get("quantile", 0.2)),
            rebal=int(p.get("rebal", 1)),
            vol_window=int(p.get("vol_window", 30)),
        )
        m = evaluate_variant(w, closes, funding_w, mask, n_trials)
        chk = check_thresholds(m)
        returns_by_id[e["id"]] = m["returns"]
        rows.append({
            "id": e["id"], "famille": e.get("famille", ""), "params": p,
            "n_periods": m["n_periods"], "sharpe": m["sharpe"], "t_stat": m["t_stat"],
            "dsr": m["dsr"], "max_drawdown": m["max_drawdown"],
            "total_return": m["total_return"], "turnover": m["turnover"],
            "sharpe_x1_5": m["sharpe_x1.5"], "sharpe_x2": m["sharpe_x2"],
            "t_x2": m["t_x2"], "pass": chk["pass"], "checks": chk["checks"],
        })

    try:
        mat = pd.DataFrame(returns_by_id)
        pbo = float(pbo_cscv(mat.to_numpy(), n_splits=10))
    except Exception:  # noqa: BLE001
        pbo = float("nan")

    passing = [r for r in rows if r["pass"]]
    pool = passing if passing else rows
    champ = max(pool, key=lambda r: (r["sharpe"], r["t_stat"]))
    verdict = "GO" if passing else "NO-GO"

    # diagnostic du champion (decomposition + Sharpe par annee), sans nouvel essai
    p_champ = dict(next(e for e in entries if e["id"] == champ["id"]).get("params", {}))
    w_champ = strategy_weights(
        funding_w, closes, elig,
        window=int(p_champ.get("window", 7)), lag=int(p_champ.get("lag_funding", 1)),
        residualize=bool(p_champ.get("residualize", False)),
        mom_lookback=int(p_champ.get("mom_lookback", 30)),
        exclude_abs=p_champ.get("exclude_abs"), threshold=p_champ.get("threshold"),
        scheme=str(p_champ.get("scheme", "z")), quantile=float(p_champ.get("quantile", 0.2)),
        rebal=int(p_champ.get("rebal", 1)), vol_window=int(p_champ.get("vol_window", 30)),
    )
    diag = decompose(w_champ, closes, funding_w, mask)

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
        "notes": (f"Meilleure variante pre-enregistree = {champ['id']} "
                  f"({champ['famille']}); OOS de developpement uniquement "
                  f"(<= 2026-05-31), hold-out exclu; n_trials={n_trials}; "
                  f"pass={len(passing)}/{len(rows)}."),
        "protocol": {**PROTO, "cost": "taker 5 bps + slippage 1 bp", "stress_x2": True,
                     "dev_end": "2026-05-31", "holdout_excluded": ">= 2026-06-01"},
        "n_dates": int(len(dates)),
        "date_first": str(dates[0]),
        "date_last": str(dates[-1]),
        "n_oos_periods": int(mask.sum()),
        "pbo": None if not np.isfinite(pbo) else pbo,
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
    ap = argparse.ArgumentParser(description="A2 — Le Porteur : evaluation OOS")
    ap.add_argument("--store", default=DEFAULT_STORE, help="racine PanelStore (chemin absolu)")
    ap.add_argument("--trials", default=str(DEFAULT_TRIALS))
    ap.add_argument("--out", default="reports/A2.json")
    args = ap.parse_args(argv)

    out = run(args.store, Path(args.trials), Path(args.out))
    print(f"A2 — {out['verdict']} | meilleure variante {out['champion_id']} | "
          f"n_trials={out['n_trials']} | OOS {out['n_oos_periods']} j "
          f"({out['date_first'][:10]} -> {out['date_last'][:10]}) | PBO={out['pbo']}")
    print(f"{'id':8s} {'Window':>6s} {'scheme':>9s} {'reb':>3s} {'Sharpe':>7s} "
          f"{'t':>6s} {'DSR':>6s} {'maxDD':>6s} {'Shx2':>6s} {'turn':>6s} {'pass':>5s}")
    for r in out["trials"]:
        print(f"{r['id']:8s} {r['params'].get('window', 0):6d} {r['params'].get('scheme', ''):>9s} "
              f"{r['params'].get('rebal', 1):3d} {r['sharpe']:7.3f} {r['t_stat']:6.2f} "
              f"{r['dsr']:6.3f} {r['max_drawdown']:6.3f} {r['sharpe_x2']:6.3f} "
              f"{r['turnover']:6.3f} {str(r['pass']):>5s}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
