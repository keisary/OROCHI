"""Chargement des données OROCHI et préparation des matrices (règle S0 identique).

DEV ≤ 2026-05-31 (hold-out 2026-06-01 → 2026-12-21 jamais lu).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_STORE = "D:/OROCHI/data"
DEV_END = "2026-05-31"


def load_panel(store_root: str = DEFAULT_STORE) -> pd.DataFrame:
    """Panel crypto_1d + funding_1d fusionnés (funding renommé 'funding')."""
    from socle.data.store import PanelStore

    st = PanelStore(store_root)
    bars = st.read_panel("crypto_1d")
    try:
        fund = st.read_panel("funding_1d")
    except FileNotFoundError:
        fund = None
    if fund is not None and not fund.empty:
        fund = fund.rename(columns={"funding_rate": "funding"})
        bars = bars.merge(fund[["ts", "symbol", "funding"]], on=["ts", "symbol"], how="left")
    return bars


def truncate_dev(panel: pd.DataFrame, end: str = DEV_END) -> pd.DataFrame:
    """Tronque le panel au développement (ts ≤ fin de journée UTC demandée)."""
    cutoff = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    ts = pd.to_datetime(panel["ts"], utc=True)
    return panel[ts <= cutoff].reset_index(drop=True)


def pivot(panel: pd.DataFrame, col: str, agg: str = "last") -> pd.DataFrame:
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc=agg)
            .sort_index().astype(float))


def eligibility(panel: pd.DataFrame, top: int = 50, min_history: int = 30,
                lookback: int = 30) -> pd.DataFrame:
    """Univers éligible : top-N par volume quote médian 30 j, historique ≥ min_history.

    Règle identique à tools/run_baselines.py::eligibility (lecture seule).
    """
    qv = pivot(panel, "quote_volume")
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False)


def prepare(panel: pd.DataFrame) -> dict:
    """Matrices larges (index = dates, colonnes = symboles) + séries de marché.

    Toutes les séries sont causales (rolling/shift uniquement, aucune donnée > t).
    """
    panel = panel.sort_values(["ts", "symbol"]).reset_index(drop=True)
    closes = pivot(panel, "close")
    highs = pivot(panel, "high")
    lows = pivot(panel, "low")
    qv = pivot(panel, "quote_volume")
    tbq = pivot(panel, "taker_buy_quote")
    funding = pivot(panel, "funding", agg="sum") if "funding" in panel.columns else None
    elig = eligibility(panel)
    dates = pd.DatetimeIndex(closes.index)
    rets = closes.pct_change()
    elig_f = elig.reindex(index=closes.index, columns=closes.columns).fillna(False).astype(bool)
    mret = rets.where(elig_f).mean(axis=1)
    mvol = mret.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(365.0)
    return {
        "panel": panel,
        "dates": dates,
        "close": closes,
        "high": highs,
        "low": lows,
        "quote_volume": qv,
        "taker_buy_quote": tbq,
        "funding": funding,
        "elig": elig_f,
        "rets": rets,
        "mret": mret,
        "mvol": mvol,
    }


def load_dev(store_root: str = DEFAULT_STORE, end: str = DEV_END) -> dict:
    """Charge, tronque DEV et prépare — vérifie qu'aucune date > DEV_END n'existe."""
    panel = load_panel(store_root)
    panel = truncate_dev(panel, end)
    dates = pd.to_datetime(panel["ts"], utc=True)
    if dates.max() > pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1):
        raise RuntimeError(f"fuite hold-out : dernière date {dates.max()}")
    return prepare(panel)
