"""DUKA1H — fenêtres de séance locales et masques overnight / intraday (causaux).

Pour un instrument et une spécification (timezone, h0, h1) :
- une séance est *complète* si toutes les barres h0..h1 sont présentes le même jour local ;
- intraday  = barres [start_ts(t), end_ts(t)) où end_ts(t) = fin de la barre h1 ;
- overnight = barres [end_ts(t), start_ts(t+1)) pour deux séances complètes consécutives.
Le rendement overnight réalisé par ces poids (close-to-close) est exactement
open(t+1)/close(t) : la somme des rendements horaires de la fenêtre télescope.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import WidePanel


@dataclass
class SessionSpec:
    tz: str
    h0: int
    h1: int

    @property
    def n_hours(self) -> int:
        return self.h1 - self.h0 + 1


def session_table(wide: WidePanel, symbol: str, spec: SessionSpec) -> pd.DataFrame:
    """Séances complètes : index = date locale (Timestamp naïf), colonnes utiles."""
    px = wide.close_ff[symbol]
    op = wide.open_[symbol]
    pres = wide.valid[symbol]
    lt = wide.ts.tz_convert(spec.tz)
    df = pd.DataFrame({
        "ts": wide.ts,
        "lh": lt.hour,
        "ld": pd.DatetimeIndex(lt.date),
        "close": px.to_numpy(),
        "open": op.to_numpy(),
        "present": pres.to_numpy(),
    })
    m = df[(df["lh"] >= spec.h0) & (df["lh"] <= spec.h1) & df["present"]]
    if m.empty:
        return pd.DataFrame(columns=["n", "start_ts", "last_ts", "end_ts", "open", "close"])
    t = m.groupby("ld").agg(
        n=("ts", "size"), start_ts=("ts", "first"), last_ts=("ts", "last"),
        open=("open", "first"), close=("close", "last"),
    )
    t = t[t["n"] == spec.n_hours].copy()
    t["end_ts"] = t["last_ts"] + pd.Timedelta(hours=1)
    return t.sort_index()


@dataclass
class Windows:
    overnight_mask: np.ndarray     # bool sur la grille horaire (barres de la fenêtre nuit)
    exit_mask: np.ndarray          # bool : barre d'ouverture de la séance suivante (gap de sortie)
    intraday_mask: np.ndarray      # bool sur la grille horaire (barres de séance)
    intraday_gap_mask: np.ndarray  # bool : barres de séance hors 1re barre (gap détenu)
    allow_overnight: np.ndarray    # bool sur la grille horaire (conditions causales)
    table: pd.DataFrame            # séances complètes + intra + next_start_ts


def build_windows(wide: WidePanel, symbol: str, spec: SessionSpec,
                  cond: str | None = None, trend: int | None = None) -> Windows:
    """Construit les masques overnight/intraday et les conditions causales.

    cond='prev_intra_neg' : la nuit qui suit la séance t n'est autorisée que si
        l'intraday de la séance t est strictement négatif (connu à la clôture de t).
    trend : la nuit qui suit t n'est autorisée que si close(t) > SMA(trend) des
        closes de séance jusqu'à t inclus (aucune donnée future).
    """
    t = session_table(wide, symbol, spec)
    n = len(wide.ts)
    on = np.zeros(n, dtype=bool)
    exit_m = np.zeros(n, dtype=bool)
    intra = np.zeros(n, dtype=bool)
    intra_gap = np.zeros(n, dtype=bool)
    allow = np.ones(n, dtype=bool)
    if t.empty:
        return Windows(on, exit_m, intra, intra_gap, allow, t)

    t = t.copy()
    t["intra"] = t["close"] / t["open"] - 1.0
    t["sma"] = t["close"].rolling(int(trend), min_periods=int(trend)).mean() if trend else np.nan
    t["next_start_ts"] = t["start_ts"].shift(-1)

    grid = wide.ts
    for i in range(len(t)):
        row = t.iloc[i]
        # intraday de la séance i : [start, end) ; gap détenu : barres après la 1re
        a = grid.searchsorted(row["start_ts"])
        b = grid.searchsorted(row["end_ts"])
        intra[a:b] = True
        intra_gap[a + 1:b] = True
        if i + 1 >= len(t):
            continue
        # fenêtre overnight entre la séance i et la séance i+1
        c = grid.searchsorted(row["end_ts"])
        d = grid.searchsorted(row["next_start_ts"])
        on[c:d] = True
        exit_m[d] = True
        ok = True
        if cond == "prev_intra_neg":
            ok = bool(row["intra"] < 0.0) and np.isfinite(row["intra"])
        if trend:
            sm = row["sma"]
            ok = ok and bool(np.isfinite(sm) and row["close"] > sm)
        if not ok:
            allow[c:d + 1] = False
    return Windows(on, exit_m, intra, intra_gap, allow, t)


def overnight_mask_only(wide: WidePanel, symbol: str, spec: SessionSpec) -> np.ndarray:
    return build_windows(wide, symbol, spec).overnight_mask


def intraday_mask_only(wide: WidePanel, symbol: str, spec: SessionSpec) -> np.ndarray:
    return build_windows(wide, symbol, spec).intraday_mask


def weekend_first_bar_mask(wide: WidePanel, symbol: str) -> np.ndarray:
    """Barre True pour la première barre de chaque dimanche UTC (retour du week-end)."""
    lt = wide.ts.tz_convert("UTC")
    dow = lt.day_of_week
    date = pd.DatetimeIndex(lt.date)
    m = np.zeros(len(wide.ts), dtype=bool)
    df = pd.DataFrame({"ts": wide.ts, "dow": dow, "ld": date})
    sun = df[df["dow"] == 6]
    if sun.empty:
        return m
    first = sun.groupby("ld")["ts"].first().to_numpy()
    idx = wide.ts.searchsorted(first)
    m[idx] = True
    return m
