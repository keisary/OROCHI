#!/usr/bin/env python
"""A2 v2 — analyse de robustesse (diagnostics, pas de nouveaux essais).

Usage : "$PY" -m approaches.a2_porteur.analyze --out reports/A2.robustness.json

Calcule, pour le champion deep (A2-E38) et la famille passante (A2-E35/E36/E37/E38/E39) :
- metriques OOS et sous-periodes (OBJECTIVE.md) ;
- bootstrap par blocs (3 seeds) : IC du Sharpe et du maxDD ;
- sensibilite : retrait des k meilleurs jours, winsorisation du funding facture,
  leave-one-symbol-out sur les plus gros contributeurs ;
- concentration (max |w|, nombre effectif de noms, poids BTC/ETH) ;
- ablation lisible des essais pre-enregistres (lit reports/A2.json).
Aucun essai n'est ajoute a trials.jsonl.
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
    DEFAULT_STORE, eligibility, load_panel, oos_mask, pivot, truncate_development,
)
from approaches.a2_porteur.src.evaluate import BASE_COST  # noqa: E402
from approaches.a2_porteur.src.pipeline import build_weights  # noqa: E402
from approaches.a2_porteur.src.signals import net_returns  # noqa: E402
from socle.backtest.metrics import max_drawdown, sharpe, t_stat  # noqa: E402
from socle.registry.trials import count_trials, load_chain, verify_chain  # noqa: E402

TRIALS_PATH = ROOT / "approaches" / "a2_porteur" / "trials.jsonl"
PASSING = ["A2-E35", "A2-E36", "A2-E37", "A2-E38", "A2-E39"]
CHAMPION = "A2-E38"
SUBPERIODS = (("2020-09", "2022-06"), ("2022-07", "2024-06"), ("2024-07", "2026-05"))


def _metrics(r: pd.Series, w: pd.DataFrame | None = None) -> dict:
    r = r.dropna()
    eq = (1.0 + r).cumprod()
    out = {"n": int(len(r)), "sharpe": float(sharpe(r)), "t_stat": float(t_stat(r)),
           "max_dd": float(max_drawdown(eq)), "total_return": float(eq.iloc[-1] - 1.0),
           "mean_ann": float(r.mean() * 365.0), "vol_ann": float(r.std() * np.sqrt(365.0)),
           "skew": float(r.skew()), "kurt": float(r.kurt()),
           "worst_day": float(r.min()), "best_day": float(r.max())}
    if w is not None:
        w = w.reindex(index=r.index)
        out["turnover"] = float(w.diff().abs().sum(axis=1).iloc[1:].mean())
    return out


def _subperiods(r: pd.Series) -> dict:
    out = {}
    for a, b in SUBPERIODS:
        lo = pd.Timestamp(a + "-01", tz="UTC")
        hi = pd.Timestamp(b + "-28", tz="UTC") + pd.Timedelta(days=3)
        x = r[(r.index >= lo) & (r.index <= hi)]
        out[f"{a}->{b}"] = {"n": int(len(x)), "sharpe": float(sharpe(x)) if len(x) > 2 else 0.0,
                            "total_return": float((1 + x).prod() - 1) if len(x) else 0.0,
                            "positive": bool(len(x) > 2 and sharpe(x) > 0)}
    return out


def _block_bootstrap(r: pd.Series, block: int = 21, n_draws: int = 1000, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    x = r.to_numpy(dtype=float)
    n = len(x)
    nb = int(np.ceil(n / block))
    starts = np.arange(n - block + 1)
    sh, dd = [], []
    for _ in range(n_draws):
        idx0 = rng.choice(starts, size=nb, replace=True)
        s = np.concatenate([x[i:i + block] for i in idx0])[:n]
        sh.append(sharpe(s))
        eq = np.cumprod(1.0 + s)
        dd.append(max_drawdown(eq))
    sh = np.asarray(sh); dd = np.asarray(dd)
    return {"seed": int(seed), "block": int(block), "n_draws": int(n_draws),
            "sharpe_mean": float(sh.mean()), "sharpe_p05": float(np.percentile(sh, 5)),
            "sharpe_p50": float(np.percentile(sh, 50)), "sharpe_p95": float(np.percentile(sh, 95)),
            "prob_sharpe_lt_0_8": float((sh < 0.8).mean()),
            "dd_p50": float(np.percentile(dd, 50)), "dd_p95": float(np.percentile(dd, 95))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=DEFAULT_STORE)
    ap.add_argument("--out", default="reports/A2.robustness.json")
    ap.add_argument("--bootstrap-draws", type=int, default=1000)
    args = ap.parse_args(argv)
    if not verify_chain(TRIALS_PATH):
        raise SystemExit("chaine d'essais invalide")
    entries = {e["id"]: e for e in load_chain(TRIALS_PATH).get("entries", [])}
    n_trials = count_trials(TRIALS_PATH)

    panel = truncate_development(load_panel(args.store))
    dates = pd.to_datetime(sorted(panel["ts"].unique()), utc=True)
    closes = pivot(panel, "close")
    funding = pivot(panel, "funding")
    elig = eligibility(panel).reindex(index=closes.index, columns=closes.columns).fillna(False)
    mask = oos_mask(len(dates))
    mk = pd.Series(mask, index=closes.index)

    cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series]] = {}

    def get(eid: str):
        if eid not in cache:
            p = dict(entries[eid]["params"])
            w, billed = build_weights(p, funding, closes, elig)
            w = w.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
            r = net_returns(w, closes, billed)
            cache[eid] = (w, billed, r)
        return cache[eid]

    out: dict = {"approach": "A2", "n_trials": int(n_trials),
                 "champion": CHAMPION, "passing": PASSING,
                 "note": "diagnostics hors registre (aucun essai ajoute)"}

    fam = {}
    for eid in PASSING:
        w, billed, r = get(eid)
        rr = r[mk]
        d = _metrics(rr)
        d["subperiods"] = _subperiods(rr)
        d["yearly"] = {str(int(y)): {"n": int(len(g)), "sharpe": float(sharpe(g)),
                                     "total_return": float((1 + g).prod() - 1)}
                       for y, g in rr.groupby(rr.index.year)}
        wa = w.abs()
        mxs = wa.max(axis=1)
        d["concentration"] = {
            "max_abs_weight_oos": float(mxs[mk].max()),
            "p99_abs_weight_oos": float(mxs[mk].quantile(0.99)),
            "days_above_10pct_oos": int((mxs[mk] > 0.10).sum()),
            "avg_names_long": float((w > 0).sum(axis=1)[mk].mean()),
            "avg_effective_names": float((1.0 / (w.pow(2).sum(axis=1)))[mk].replace([np.inf], np.nan).mean()),
            "avg_w_BTC": float(w["BTCUSDT"].abs()[mk].mean()) if "BTCUSDT" in w.columns else None,
            "avg_w_ETH": float(w["ETHUSDT"].abs()[mk].mean()) if "ETHUSDT" in w.columns else None,
        }
        fam[eid] = d
    out["family"] = fam

    # ---- robustesse du champion ----
    w, billed, r = get(CHAMPION)
    rr = r[mk]
    rob: dict = {}
    base = _metrics(rr)
    rob["base"] = base
    rob["drop_best_k_days"] = {str(k): float(sharpe(rr.sort_values().iloc[:-k])) for k in (1, 3, 5, 10)}
    rob["winsor_funding_billed"] = {}
    for cap in (0.01, 0.02, 0.05):
        r2 = net_returns(w, closes, billed.clip(-cap, cap))[mk]
        rob["winsor_funding_billed"][f"{cap:.2f}"] = {"sharpe": float(sharpe(r2)),
                                                      "max_dd": float(max_drawdown((1 + r2).cumprod()))}
    rob["bootstrap"] = [_block_bootstrap(rr, seed=s, n_draws=int(args.bootstrap_draws))
                        for s in (1, 2, 3)]
    # leave-one-symbol-out sur les plus gros contributeurs (zero le poids du nom, sans renorm)
    contrib = (w.mul(closes.pct_change().shift(-1).fillna(0.0)) - w.mul(billed.fillna(0.0)))
    cm = contrib[mk].sum().abs().nlargest(8)
    loo = {}
    for sym in cm.index:
        w2 = w.copy()
        w2[sym] = 0.0
        r2 = net_returns(w2, closes, billed)[mk]
        loo[sym] = {"sharpe": float(sharpe(r2)), "max_dd": float(max_drawdown((1 + r2).cumprod())),
                    "share_of_abs_contrib": float(cm[sym] / contrib[mk].sum().abs().sum())}
    rob["leave_one_symbol_out"] = loo
    rob["loo_sharpe_min"] = float(min(v["sharpe"] for v in loo.values()))
    rob["loo_sharpe_max"] = float(max(v["sharpe"] for v in loo.values()))
    out["robustness"] = rob

    # ---- nested : distribution des configs choisies ----
    nested = {}
    rep = ROOT / "reports" / "A2.json"
    if rep.exists():
        d = json.loads(rep.read_text(encoding="utf-8"))
        for row in d.get("trials", []):
            if row["id"] in ("A2-E31", "A2-E32") and row.get("nested_journal"):
                ch = row["nested_journal"]
                counts: dict[str, int] = {}
                for x in ch:
                    cfg = x["chosen"]
                    key = f"w{cfg['window']}|q{cfg['quantile']}|age{cfg['min_age']}|vt{cfg['vol_target']}"
                    counts[key] = counts.get(key, 0) + 1
                nested[row["id"]] = {"n_folds": len(ch), "chosen_counts": counts,
                                     "inner_sharpe_mean": float(np.mean([x["inner_sharpe"] for x in ch])),
                                     "inner_sharpe_min": float(np.min([x["inner_sharpe"] for x in ch])),
                                     "inner_sharpe_max": float(np.max([x["inner_sharpe"] for x in ch]))}
    out["nested"] = nested

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path} | champion {CHAMPION} | n_trials={n_trials}")
    print(f"champion: Sharpe {base['sharpe']:.3f} t {base['t_stat']:.2f} maxDD {base['max_dd']:.3f} "
          f"skew {base['skew']:.2f} kurt {base['kurt']:.2f} vol {base['vol_ann']:.3f}")
    print("drop best days:", {k: round(v, 3) for k, v in rob["drop_best_k_days"].items()})
    print("winsor funding:", {k: round(v["sharpe"], 3) for k, v in rob["winsor_funding_billed"].items()})
    print("bootstrap:", [(b["seed"], round(b["sharpe_p05"], 2), round(b["sharpe_p50"], 2),
                          round(b["sharpe_p95"], 2), round(b["prob_sharpe_lt_0_8"], 3)) for b in rob["bootstrap"]])
    print("LOO sharpe range:", round(rob["loo_sharpe_min"], 3), "-", round(rob["loo_sharpe_max"], 3))
    print("family:", {k: (round(v["sharpe"], 3), round(v["max_dd"], 3)) for k, v in fam.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
