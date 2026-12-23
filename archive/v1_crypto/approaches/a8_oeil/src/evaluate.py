"""A8 — chargement, univers, walk-forward purge et evaluation (regles COMMON)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits
from socle.data.store import PanelStore

#: aucune donnee posterieure au 2026-05-31 n'entre dans le developpement A8.
CUTOFF = pd.Timestamp("2026-05-31", tz="UTC")
EVAL_START = pd.Timestamp("2023-06-01", tz="UTC")
PROTO = {"train": 365, "test": 90, "embargo": 7}
COSTS = {"taker_bps": 5.0, "slippage_bps": 1.0}
STRESS = (1.0, 1.5, 2.0)

THRESHOLDS = {
    "sharpe_oos_min": 0.8,
    "t_min": 2.0,
    "dsr_min": 0.95,
    "max_dd_max": 0.25,
    "sharpe_x2_min": 0.8,
}


def truncate_cutoff(df: pd.DataFrame, cutoff: pd.Timestamp = CUTOFF) -> pd.DataFrame:
    """Tronque un panneau/dates a ts <= cutoff (hold-out final jamais touche)."""
    ts = pd.to_datetime(df["ts"], utc=True)
    return df.loc[ts <= cutoff].reset_index(drop=True)


def load_daily(store_root: str | Path = "D:/OROCHI/data",
               cutoff: pd.Timestamp = CUTOFF) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel crypto_1d + funding_1d, tronques a <= cutoff."""
    st = PanelStore(store_root)
    bars = st.read_panel("crypto_1d")
    bars["ts"] = pd.to_datetime(bars["ts"], utc=True)
    bars = truncate_cutoff(bars, cutoff)
    fund = st.read_panel("funding_1d")
    fund["ts"] = pd.to_datetime(fund["ts"], utc=True)
    fund = truncate_cutoff(fund, cutoff)
    fund = fund.rename(columns={"funding_rate": "funding"})
    return bars, fund


def eligibility(panel: pd.DataFrame, top: int = 50, min_history: int = 30,
                lookback: int = 30) -> pd.DataFrame:
    """Univers eligible : top-N par volume quote median 30j, historique >= min_history.

    Copie fidele de la regle de ``tools/run_baselines.py``.
    """
    qv = panel.pivot_table(index="ts", columns="symbol", values="quote_volume",
                           aggfunc="last").sort_index()
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False)


def oos_mask(n: int, train: int = PROTO["train"], test: int = PROTO["test"],
             embargo: int = PROTO["embargo"]) -> np.ndarray:
    """Union des fenetres test du walk-forward purge (indices de lignes)."""
    m = np.zeros(int(n), dtype=bool)
    for _ts, _te, ss, se in purged_splits(int(n), train, test, embargo):
        m[int(ss):int(se)] = True
    return m


def pivot(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc="last")
            .sort_index().astype(float))


def evaluate_weights(weights: pd.DataFrame, closes: pd.DataFrame,
                     funding: pd.DataFrame | None, mask: np.ndarray,
                     n_trials: int = 1, costs: dict | None = None,
                     stress: tuple[float, ...] = STRESS) -> dict:
    """Backtest panel (moteur du socle) + metriques OOS + stress couts."""
    c = dict(COSTS if costs is None else costs)
    base = CostModel(**c)
    rec: dict = {}
    for mult in stress:
        res = run_panel_backtest(weights, closes, base.scaled(mult), funding_daily=funding)
        r = res["returns"][mask]
        m = summarize_metrics(r, weights=weights[mask], n_trials=n_trials)
        rec[f"sharpe_x{mult}"] = float(m["sharpe"])
        rec[f"t_x{mult}"] = float(m["t_stat"])
        if abs(mult - 1.0) < 1e-12:
            rec.update({
                "n_periods": int(m["n_periods"]),
                "total_return": float(m["total_return"]),
                "max_drawdown": float(m["max_drawdown"]),
                "dsr": float(m["dsr"]),
                "turnover": float(m.get("turnover", 0.0)),
            })
    rec["sharpe_oos"] = rec["sharpe_x1.0"]
    rec["t"] = rec["t_x1.0"]
    rec["sharpe_x2"] = rec.get("sharpe_x2.0", float("nan"))
    return rec


def verdict_for(primary: dict, tsmom: dict, checks: dict | None = None) -> tuple[str, dict]:
    """GO si et seulement si tous les seuils COMMON passent sur le trial primaire."""
    chk = {
        "sharpe>=0.8": bool(primary["sharpe_oos"] >= THRESHOLDS["sharpe_oos_min"]),
        "t>=2": bool(primary["t"] >= THRESHOLDS["t_min"]),
        "dsr>=0.95": bool(primary["dsr"] >= THRESHOLDS["dsr_min"]),
        "maxdd<0.25": bool(primary["max_drawdown"] < THRESHOLDS["max_dd_max"]),
        "sharpe_x2>=0.8": bool(primary["sharpe_x2"] >= THRESHOLDS["sharpe_x2_min"]),
        "bat_tsmom_30_sharpe": bool(primary["sharpe_oos"] > tsmom["sharpe_oos"]),
        "bat_tsmom_30_t": bool(primary["t"] > tsmom["t"]),
    }
    if checks:
        chk.update({k: bool(v) for k, v in checks.items()})
    ok = all(chk.values())
    return ("GO" if ok else "NO-GO"), chk
