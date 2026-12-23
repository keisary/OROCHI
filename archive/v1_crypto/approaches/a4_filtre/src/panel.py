"""Chargement du panel, pivots et univers eligible (regle S0 identique)."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_STORE = "D:/OROCHI/data"
# Hold-out final 2026-06-01 -> 2026-12-21 : interdit en Phase 2 (dev).
DEV_END = "2026-05-31"


def truncate_dev(panel: pd.DataFrame, end: str = DEV_END) -> pd.DataFrame:
    """Tronque le panel au developpement (ts <= fin de journee UTC demandee)."""
    cutoff = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    ts = pd.to_datetime(panel["ts"], utc=True)
    return panel[ts <= cutoff].reset_index(drop=True)


def load_panel(store_root: str = DEFAULT_STORE) -> pd.DataFrame:
    """Panel crypto_1d + funding_1d fusionnes (funding renomme 'funding')."""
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


def latest_complete_dates(panel: pd.DataFrame) -> pd.DatetimeIndex:
    """Dates triees en excluant la derniere barre (journee en cours, incomplete)."""
    dates = pd.to_datetime(sorted(panel["ts"].unique()), utc=True)
    return pd.DatetimeIndex(dates[:-1])


def exclude_last_bar(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    dates = latest_complete_dates(panel)
    return panel[panel["ts"].isin(dates)].reset_index(drop=True), dates


def pivot(panel: pd.DataFrame, col: str, agg: str = "last") -> pd.DataFrame:
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc=agg)
            .sort_index().astype(float))


def eligibility(panel: pd.DataFrame, top: int = 50, min_history: int = 30,
                lookback: int = 30) -> pd.DataFrame:
    """Univers eligible : top-N par volume quote median 30j, avec >= min_history jours.

    Regle identique a tools/run_baselines.py::eligibility (lecture seule).
    """
    qv = pivot(panel, "quote_volume")
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False)


def renormalize(w: pd.DataFrame) -> pd.DataFrame:
    """Renormalise |w|=1 chaque jour (0 si aucune position)."""
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(den, axis=0).fillna(0.0)
