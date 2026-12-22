"""Scoring de sentiment reproductible et point-in-time (A9 Le Lecteur).

Deux briques, sans clé API :
- Fear & Greed Index (alternative.me), historique quotidien 2018-> : score centré
  dans [-1, 1], lissé puis normalisé en z-score temporel ;
- lexique de polarité (VADER-like adapté crypto) pour les titres d'actualité,
  utilisé comme substitut déterministe d'un LLM.

Toutes les transformations sont causales : la valeur utilisée pour la barre ``t``
ne dépend que d'observations horodatées strictement avant ``t`` (décalage
``lag_days``). Aucune interpolation vers le futur.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

# --- Lexique de polarité ------------------------------------------------------

POSITIVE_WORDS = frozenset("""
    surge surges surged soaring soar soars rally rallies rallied gain gains gained
    bullish adoption adopt adopts adopted approve approves approved approval etf
    inflow inflows record breakout breaks upgrade upgrades partnership launch
    launches launched recover recovers recovered recovery optimism optimistic boom
    jumps jump jumped climbs climb climbed rises rise rose rising rebound rebounds
    rebounded accumulate accumulation buy buys buying support supports supported
    breakthrough win wins winning boost boosts boosted expand expands expansion
    positive upside momentum strong strength demand growth grew
""".split())

NEGATIVE_WORDS = frozenset("""
    crash crashes crashed plunge plunges plunged drop drops dropped fall falls fell
    falling bearish hack hacks hacked exploit exploited breach ban bans banned
    lawsuit sues sued sue outflow outflows liquidation liquidated liquidations
    bankrupt bankruptcy fraud scam ponzi fear slump slumps slumping selloff sell-off
    dump dumps dumped plummets plummet plummeted tumbles tumble tumbled slides slide
    slid sinks sink sank plunging warning warns warned risk risks loss losses lose
    loses lost weak weakness decline declines declined downturn correction steals
    stolen theft negative downside sell sells selling pressure
""".split())

NEGATORS = frozenset("""
    not no never without neither nor cannot can't won't don't doesn't isn't aren't
    didn't wasn't weren't hardly barely
""".split())

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def lexicon_score(text: str, positive: Iterable[str] | None = None,
                  negative: Iterable[str] | None = None,
                  negators: Iterable[str] | None = None) -> float:
    """Polarité moyenne des mots porteurs, bornée dans [-1, 1].

    Chaque mot positif (resp. négatif) contribue +1 (resp. -1), inversé si un
    négateur le précède à moins de 3 tokens. Sans mot porteur : 0.0 (neutre).
    """
    pos = POSITIVE_WORDS if positive is None else frozenset(positive)
    neg = NEGATIVE_WORDS if negative is None else frozenset(negative)
    negs = NEGATORS if negators is None else frozenset(negators)
    tokens = _WORD_RE.findall(str(text).lower())
    if not tokens:
        return 0.0
    total = 0.0
    count = 0
    for i, tok in enumerate(tokens):
        if tok in pos:
            polarity = 1.0
        elif tok in neg:
            polarity = -1.0
        else:
            continue
        if any(w in negs for w in tokens[max(0, i - 3):i]):
            polarity = -polarity
        total += polarity
        count += 1
    if count == 0:
        return 0.0
    return float(max(-1.0, min(1.0, total / count)))


# --- Fear & Greed Index -------------------------------------------------------


def parse_fng_json(payload) -> pd.DataFrame:
    """Convertit la réponse JSON alternative.me en DataFrame [ts, value]."""
    data = payload.get("data", []) if isinstance(payload, dict) else list(payload or [])
    rows = []
    for item in data:
        try:
            ts = pd.to_datetime(int(item["timestamp"]), unit="s", utc=True)
            value = float(item["value"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append({"ts": ts, "value": value})
    if not rows:
        return pd.DataFrame(columns=["ts", "value"])
    return (pd.DataFrame(rows).sort_values("ts")
            .drop_duplicates("ts", keep="last").reset_index(drop=True))


def load_fng_csv(path) -> pd.Series:
    """Charge un CSV [ts, value] et retourne une Series UTC indexée par jour."""
    df = pd.read_csv(path)
    ts = pd.DatetimeIndex(pd.to_datetime(df["ts"], utc=True)).normalize()
    values = pd.to_numeric(df["value"], errors="raise").astype(float)
    if values.isna().any() or (values < 0).any() or (values > 100).any():
        raise ValueError("FNG: valeurs hors [0, 100] ou manquantes")
    s = pd.Series(values.to_numpy(), index=ts, name="fng_value")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def center_score(values) -> pd.Series:
    """Score centré (v - 50) / 50, borné dans [-1, 1]."""
    s = pd.Series(values, dtype="float64")
    return ((s - 50.0) / 50.0).clip(-1.0, 1.0)


def rolling_zscore(series, window: int = 365, min_periods: int = 180) -> pd.Series:
    """Z-score temporel causal (fenêtre glissante trailing)."""
    s = pd.Series(series, dtype="float64").sort_index()
    win = int(window)
    mp = int(min_periods)
    mu = s.rolling(win, min_periods=mp).mean()
    sd = s.rolling(win, min_periods=mp).std(ddof=0).replace(0.0, np.nan)
    return (s - mu) / sd


def _utc_index(dates) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    return idx


def daily_fng_series(fng, start=None, end=None) -> pd.Series:
    """Réindexe sur le calendrier quotidien UTC et reporte la dernière valeur (ffill)."""
    s = pd.Series(fng, dtype="float64")
    s.index = _utc_index(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if s.empty:
        return s.rename("fng_value")
    start_ts = s.index.min() if start is None else _utc_index([start])[0].normalize()
    end_ts = s.index.max() if end is None else _utc_index([end])[0].normalize()
    start_ts = max(start_ts, s.index.min())
    cal = pd.date_range(start_ts, end_ts, freq="D", tz="UTC")
    out = s.reindex(cal).ffill()
    if out.isna().any():
        raise ValueError("FNG: trou avant la première observation")
    return out.rename("fng_value")


def fng_features(fng, bar_dates, smooth_window: int = 7, z_window: int = 365,
                 z_min_periods: int = 180, lag_days: int = 1) -> pd.DataFrame:
    """Features FNG alignées sur les barres, strictement antérieures (lag_days).

    Pour une barre de date ``t`` (00:00 UTC), la feature utilise la valeur FNG
    horodatée au plus tard ``t - lag_days`` (``lag_days=1`` par défaut).
    """
    if int(lag_days) < 0:
        raise ValueError("lag_days doit être >= 0")
    bar_idx = _utc_index(bar_dates).normalize()
    fng_series = pd.Series(fng, dtype="float64")
    fng_dates = _utc_index(fng_series.index).normalize()
    fng_series.index = fng_dates
    start = fng_dates.min() if len(fng_dates) else bar_idx.min()
    end = max(fng_dates.max(), bar_idx.max()) if len(fng_dates) else bar_idx.max()
    daily = daily_fng_series(fng_series, start=start, end=end)
    score = center_score(daily).rename("fng_score")
    smooth = (score.rolling(int(smooth_window), min_periods=int(smooth_window))
              .mean().rename("fng_smooth"))
    z = rolling_zscore(smooth, window=z_window, min_periods=z_min_periods).rename("fng_z")
    delta7 = score.diff(7).rename("fng_delta7")
    frame = pd.concat([daily.rename("fng_value"), score, smooth, z, delta7], axis=1)
    if int(lag_days) > 0:
        frame = frame.shift(int(lag_days))
    out = frame.reindex(bar_idx)
    out.index.name = "ts"
    return out
