"""OROCHI v3 — Porte 2 : utilitaires d'event studies (DEV uniquement).

Hypothèses de coût : coût round-trip = 0,5·(spread_bps entrée + spread_bps sortie) + 1,0 bp
(0,5 bp de slippage par côté, cohérent avec le juge v2). Stress ×2 = 2 × coût.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import TZ, load_v3_panel  # noqa: E402

PAIRS_FOR_CCY = {
    "EUR": "EURUSD",
    "GBP": "GBPUSD",
    "AUD": "AUDUSD",
    "NZD": "NZDUSD",
    "JPY": "USDJPY",
    "CHF": "USDCHF",
    "CAD": "USDCAD",
}
INVERT = {"JPY", "CHF", "CAD"}  # paires USD/XXX → devise = 1/prix
CCYS = ["EUR", "GBP", "AUD", "NZD", "JPY", "CHF", "CAD", "USD"]


def load_closes_ends() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Closes et spreads indexés par l'heure de FIN de barre (ts + 1h), UTC naïf (naïf = UTC)."""
    p = load_v3_panel()
    p["tsn"] = p["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    p["end"] = p["tsn"] + pd.Timedelta(hours=1)
    cl = p.pivot(index="end", columns="symbol", values="close").sort_index()
    sp = p.pivot(index="end", columns="symbol", values="spread_bps").sort_index()
    return cl, sp


def ccy_prices(cl: pd.DataFrame) -> pd.DataFrame:
    """Prix des 8 devises en USD-térme + indice USD géométrique (EUR, GBP, AUD, NZD, JPY, CHF, CAD, USD)."""
    out = {}
    for c, sym in PAIRS_FOR_CCY.items():
        out[c] = 1.0 / cl[sym] if c in INVERT else cl[sym]
    usd = None
    for c in PAIRS_FOR_CCY:
        inv = 1.0 / out[c]
        usd = inv if usd is None else usd * inv
    out["USD"] = usd ** (1.0 / len(PAIRS_FOR_CCY))
    return pd.DataFrame(out)


def spread_for_ccy(sp: pd.DataFrame) -> pd.DataFrame:
    """Spread bps de la paire de chaque devise ; USD = moyenne des 7 spreads."""
    out = {c: sp[PAIRS_FOR_CCY[c]] for c in PAIRS_FOR_CCY}
    out["USD"] = sp[list(PAIRS_FOR_CCY.values())].mean(axis=1)
    return pd.DataFrame(out)


def window_stats(
    px_c: pd.Series, sp_c: pd.Series, T1: pd.DatetimeIndex, T2: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Rendements brut (bps) et coût (bps) pour des fenêtres [T1→T2] (timestamps de fin)."""
    p1 = px_c.reindex(T1).to_numpy(dtype=float)
    p2 = px_c.reindex(T2).to_numpy(dtype=float)
    s1 = sp_c.reindex(T1).to_numpy(dtype=float)
    s2 = sp_c.reindex(T2).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = (p2 / p1 - 1.0) * 1e4
    c = 0.5 * (s1 + s2) + 1.0
    ok = np.isfinite(g) & np.isfinite(c)
    g[~ok] = np.nan
    c[~ok] = np.nan
    return g, c


def biz_daily_dates(cl: pd.DataFrame) -> pd.DatetimeIndex:
    """Dates UTC (naïves) où le marché FX a des données (index = dates)."""
    d = pd.DatetimeIndex(cl.index.normalize().unique()).sort_values()
    return d


def last_biz_days_of_month(dates: pd.DatetimeIndex) -> set:
    """3 derniers jours ouvrés (lun-ven) de chaque mois."""
    d = pd.DatetimeIndex(dates)
    d = d[d.day_of_week < 5]
    df = pd.DataFrame({"d": d, "y": d.year, "m": d.month})
    out = set()
    for _, g in df.groupby(["y", "m"]):
        out |= set(g["d"].sort_values().iloc[-3:].tolist())
    return out


def last_biz_day_of_quarter(dates: pd.DatetimeIndex) -> set:
    d = pd.DatetimeIndex(dates)
    d = d[d.day_of_week < 5]
    df = pd.DataFrame({"d": d, "y": d.year, "q": d.quarter})
    out = set()
    for _, g in df.groupby(["y", "q"]):
        out.add(g["d"].sort_values().iloc[-1])
    return out


def tz_shift_closes(cl: pd.DataFrame, tz_name: str) -> pd.DataFrame:
    """Closes indexés en heure locale (tz-aware) — pour les heures locales exactes."""
    idx = pd.DatetimeIndex(cl.index).tz_localize("UTC").tz_convert(TZ[tz_name])
    x = cl.copy()
    x.index = idx
    return x


def hour_pivot(cl: pd.DataFrame, tz_name: str, hour: int) -> pd.Series:
    """Série des closes à l'heure locale `hour` (valeur au timestamp local hour:00), indexée par date locale."""
    x = tz_shift_closes(cl, tz_name)
    m = x.index.hour == hour
    s = x[m]
    d = pd.DatetimeIndex(s.index.date)
    s.index = d
    return s[~s.index.duplicated(keep="last")]


def local_utc_times(date: pd.Timestamp, tz_name: str, hour: int, minute: int = 0) -> pd.Timestamp:
    """UTC naïf du moment local (date + hour:minute) dans le fuseau tz_name."""
    loc = pd.Timestamp(date).tz_localize(TZ[tz_name]) + pd.Timedelta(hours=hour, minutes=minute)
    return loc.tz_convert("UTC").tz_localize(None)
