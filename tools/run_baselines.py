#!/usr/bin/env python
"""S0 — baselines sur DEV (<= 2021-12-31), pour 1h et 4h.

Baselines (rééquilibrage QUOTIDIEN : poids calculés à la dernière barre du jour, portés
jusqu'à la dernière barre du jour suivant ; pas de vol-target : le Sharpe est invariant à
l'échelle, la volatilité est reportée) :
  - tsmom_5j / tsmom_20j : signe du rendement 5 j / 20 j (clôtures quotidiennes),
    dé-moyenné cross-section (dollar-neutre), |w|₁ = 1 ;
  - random_weights : poids aléatoires N(0,1) dé-moyennés, |w|₁ = 1, seed 42 ;
  - equal_weight_long : long équipondéré des 25 instruments.
Coûts du juge : CostModel(slippage 0,5 bp, mult 1) + stress ×2.

Usage : "$PY" tools/run_baselines.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.config import BARS_PER_YEAR, DEV_END  # noqa: E402
from socle.costs import CostModel  # noqa: E402
from socle.engine import run_backtest  # noqa: E402
from socle.metrics import summarize  # noqa: E402

PANELS = ROOT / "data" / "panels"
REPORTS = ROOT / "reports"


def load_dev(tf: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(PANELS / f"fx_{tf}.parquet", columns=["ts", "symbol", "close", "spread_bps"])
    p = p[p["ts"] <= DEV_END]
    closes = p.pivot(index="ts", columns="symbol", values="close").sort_index()
    spread = p.pivot(index="ts", columns="symbol", values="spread_bps").sort_index()
    return closes, spread


def daily_last_timestamps(closes: pd.DataFrame) -> pd.DatetimeIndex:
    """Dernière barre de chaque journée UTC (les jours sans barre sont absents)."""
    s = pd.Series(closes.index, index=closes.index)
    return pd.DatetimeIndex(s.groupby(closes.index.normalize()).max().to_numpy())


def _normalize(w: pd.DataFrame) -> pd.DataFrame:
    w = w.sub(w.mean(axis=1), axis=0)
    s = w.abs().sum(axis=1)
    return w.div(s.replace(0.0, np.nan), axis=0).fillna(0.0)


def _to_hourly(w_daily: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
    """Poids quotidiens portés sur la grille horaire (ffill causal : la valeur d'un jour
    n'apparaît qu'à partir de sa propre dernière barre)."""
    return w_daily.reindex(closes.index, method="ffill").fillna(0.0)


def tsmom_daily_weights(cd: pd.DataFrame, k_days: int) -> pd.DataFrame:
    return _normalize(np.sign(cd / cd.shift(k_days) - 1.0).fillna(0.0))


def random_daily_weights(cd: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.standard_normal(cd.shape), index=cd.index, columns=cd.columns)
    return _normalize(x)


def equal_weight(closes: pd.DataFrame) -> pd.DataFrame:
    w = pd.DataFrame(1.0, index=closes.index, columns=closes.columns).where(closes.notna(), 0.0)
    s = w.sum(axis=1)
    return w.div(s.replace(0.0, np.nan), axis=0).fillna(0.0)


def evaluate(name: str, w: pd.DataFrame, closes: pd.DataFrame, spread: pd.DataFrame, ppy: int) -> dict:
    res = run_backtest(w, closes, spread, CostModel())
    res2 = run_backtest(w, closes, spread, CostModel(mult=2.0))
    out = summarize(res.returns, res.turnover, ppy, n_trials=1)
    out["sharpe_x2"] = summarize(res2.returns, res2.turnover, ppy, n_trials=1)["sharpe"]
    out["gross_sharpe"] = summarize(res.gross, None, ppy, n_trials=1)["sharpe"]
    out["vol_ann"] = float(res.returns.std() * np.sqrt(ppy))
    out["fees_bps_bar"] = float(res.fees.mean() * 1e4)
    out["name"] = name
    return out


def run_tf(tf: str) -> list[dict]:
    closes, spread = load_dev(tf)
    ppy = BARS_PER_YEAR[tf]
    dts = daily_last_timestamps(closes)
    cd = closes.loc[dts]
    rows = []
    for k in (5, 20):
        wd = tsmom_daily_weights(cd, k)
        rows.append(evaluate(f"tsmom_{k}j", _to_hourly(wd, closes), closes, spread, ppy))
    rows.append(evaluate("random_weights", _to_hourly(random_daily_weights(cd), closes), closes, spread, ppy))
    rows.append(evaluate("equal_weight_long", equal_weight(closes), closes, spread, ppy))
    return rows


def _fmt(v: float, nd: int = 2) -> str:
    if isinstance(v, float) and not np.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}"


def main() -> int:
    REPORTS.mkdir(exist_ok=True)
    out = {"generated_for": "S0 baselines — DEV <= 2021-12-31", "rebalance": "daily", "tf": {}}
    lines = [
        "# S0 — baselines (DEV ≤ 2021-12-31)",
        "",
        "Rééquilibrage **quotidien** (poids calculés à la dernière barre du jour) · "
        "coûts ½ spread réel + 0,5 bp slippage · stress ×2 · pas de vol-target.",
        "",
    ]
    for tf in ("1h", "4h"):
        rows = run_tf(tf)
        out["tf"][tf] = rows
        lines += [
            f"## {tf}",
            "",
            "| baseline | Sharpe | t | vol ann | maxDD | total | turnover/bar | frais (bps/bar) "
            "| Sharpe ×2 | gross Sharpe |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(
                f"| {r['name']} | {_fmt(r['sharpe'])} | {_fmt(r['t_stat'])} | {_fmt(r['vol_ann'], 3)} | "
                f"{_fmt(r['max_drawdown'], 3)} | {_fmt(r['total_return'] * 100, 1)} % | "
                f"{_fmt(r['turnover'], 3)} | {_fmt(r['fees_bps_bar'], 3)} | "
                f"{_fmt(r['sharpe_x2'])} | {_fmt(r['gross_sharpe'])} |"
            )
        lines.append("")
        print(tf)
        for r in rows:
            print(
                "  ",
                r["name"],
                "sharpe",
                round(r["sharpe"], 3),
                "t",
                round(r["t_stat"], 2),
                "dd",
                round(r["max_drawdown"], 3),
                "turn",
                round(r["turnover"], 3),
                "x2",
                round(r["sharpe_x2"], 3),
                "gross",
                round(r["gross_sharpe"], 2),
            )
    (REPORTS / "S0-baselines.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (REPORTS / "S0-baselines.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
