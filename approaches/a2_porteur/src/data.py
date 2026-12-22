"""Donnees, univers eligible et decoupage OOS pour l'approche A2.

Regles reproduites depuis ``tools/run_baselines.py`` (S0) :
- panel ``crypto_1d`` + ``funding_1d`` (colonne ``funding`` = somme des fixings du jour) ;
- univers eligible : top 50 par volume quote median 30 j, historique >= 30 j ;
- walk-forward purge : train 365 / test 90 / embargo 7, OOS = union des fenetres test ;
- hold-out final 2026-06-01 -> 2026-12-21 JAMAIS utilise : troncature ts <= 2026-05-31.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.walkforward import purged_splits
from socle.data.store import PanelStore

PROTO = {"train": 365, "test": 90, "embargo": 7}
TOP = 50
MIN_HISTORY = 30
LOOKBACK = 30
# ts des barres quotidiennes = open time 00:00 UTC ; la barre 2026-05-31 est la
# derniere barre de developpement autorisee (le hold-out commence le 2026-06-01).
HOLDOUT_START = pd.Timestamp("2026-06-01", tz="UTC")
DEV_END = pd.Timestamp("2026-05-31", tz="UTC")
DEFAULT_STORE = "D:/OROCHI/data"


def load_panel(store_root: str = DEFAULT_STORE) -> pd.DataFrame:
    """Charge crypto_1d + funding_1d (chemin absolu) et fusionne la colonne funding."""
    store = PanelStore(store_root)
    bars = store.read_panel("crypto_1d")
    if "funding" not in bars.columns:
        fund = store.read_panel("funding_1d").rename(columns={"funding_rate": "funding"})
        bars = bars.merge(fund[["ts", "symbol", "funding"]], on=["ts", "symbol"], how="left")
    bars["ts"] = pd.to_datetime(bars["ts"], utc=True)
    return bars


def truncate_development(panel: pd.DataFrame, end: pd.Timestamp = DEV_END) -> pd.DataFrame:
    """Ne garde que ts <= 2026-05-31 UTC (aucune ligne de hold-out)."""
    ts = pd.to_datetime(panel["ts"], utc=True)
    end = pd.Timestamp(end)
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    out = panel.loc[ts <= end].copy()
    out["ts"] = pd.to_datetime(out["ts"], utc=True)
    return out.sort_values(["ts", "symbol"]).reset_index(drop=True)


def pivot(panel: pd.DataFrame, col: str, agg: str = "last") -> pd.DataFrame:
    """Passe du panel long (ts x symbol) a une matrice large date x symbole."""
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc=agg)
            .sort_index().astype(float))


def eligibility(panel: pd.DataFrame, top: int = TOP, min_history: int = MIN_HISTORY,
                lookback: int = LOOKBACK) -> pd.DataFrame:
    """Univers eligible point-in-time : top-N par volume quote median 30 j, hist >= 30 j.

    Regle identique a ``tools/run_baselines.eligibility`` (donnees passees uniquement).
    """
    qv = pivot(panel, "quote_volume")
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False)


def oos_mask(n: int, train: int = PROTO["train"], test: int = PROTO["test"],
             embargo: int = PROTO["embargo"]) -> np.ndarray:
    """Masque boolen des periodes OOS = union des fenetres test de purged_splits."""
    m = np.zeros(int(n), dtype=bool)
    for _tr_s, _tr_e, ss, se in purged_splits(int(n), int(train), int(test), int(embargo)):
        m[ss:se] = True
    return m
