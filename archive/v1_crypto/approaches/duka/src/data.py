"""Données DUKA : chargement DEV, validité des barres, matrices wide, univers.

RÈGLE ABSOLUE : le panel est tronqué à ts <= 2018-12-31 dès la lecture.
Le hold-out 2019-01-01 -> 2026-12-19 n'est jamais lu, ni pour les features, ni
pour les labels, ni pour l'évaluation.

Nettoyage causal des barres (pré-enregistré dans PREREGISTRATION.md) :
une barre est valide si OHLC cohérent, high/low-1 <= 50 %, ask/close à ±2 %,
spread >= 0 et <= 200 bps, et |close / dernier close valide - 1| <= 20 %.
Une barre invalide est traitée comme manquante (close ffilled pour les rendements,
poids gelé 10 jours puis sortie).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from socle.data.store import PanelStore

DEV_END = "2018-12-31"
HOLDOUT_START = "2019-01-01"
DEFAULT_STORE = "D:/OROCHI/data"

# Paramètres de nettoyage / univers (pré-enregistrés)
MAX_RANGE = 0.50          # high/low - 1 <= 50 %
MAX_ASK_GAP = 0.02        # |ask/close - 1| <= 2 %
MAX_SPREAD_BPS = 200.0    # spread/close <= 200 bps
MAX_ABS_RET = 0.20        # |rendement quotidien vs dernier close valide| <= 20 %
MIN_VALID_BARS = 500      # sur DEV (~2 ans)
MAX_INVALID_FRAC = 0.01
MAX_MED_SPREAD_BPS = 10.0 # filtre de coût (médiane DEV)
VOL_FLOOR_STATIC = 0.04
VOL_CAP_STATIC = 0.40
MIN_HISTORY = 253         # barres valides avant d'être éligible (signal 252 j)
ROLL_SPREAD_WINDOW = 252
ROLL_SPREAD_MIN = 126
HOLD_DAYS = 10            # jours sans barre valide avant de solder une ligne


def load_dev_panel(store_root: str = DEFAULT_STORE) -> pd.DataFrame:
    """Lit le panel Dukascopy et le tronque à DEV (ts <= 2018-12-31)."""
    p = PanelStore(store_root).read_panel("duka_1d", end=DEV_END)
    p["ts"] = pd.to_datetime(p["ts"], utc=True)
    p = p.sort_values(["symbol", "ts"]).reset_index(drop=True)
    if p["ts"].max() > pd.Timestamp(DEV_END, tz="UTC"):
        raise AssertionError("panel DEV contient des dates > 2018-12-31")
    for col in ("open", "high", "low", "close", "ask_close", "spread", "volume"):
        p[col] = pd.to_numeric(p[col], errors="coerce").astype(float)
    return p


def clean_bars(panel: pd.DataFrame) -> pd.DataFrame:
    """Ajoute ``valid`` (bool) et ``close_clean`` (NaN si barre invalide)."""
    p = panel.sort_values(["symbol", "ts"]).reset_index(drop=True).copy()
    o, h, l, c = p["open"].to_numpy(), p["high"].to_numpy(), p["low"].to_numpy(), p["close"].to_numpy()
    ask, sp = p["ask_close"].to_numpy(), p["spread"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        basic = (
            np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
            & (o > 0) & (h > 0) & (l > 0) & (c > 0)
            & (h >= l)
            & (h >= np.maximum(o, c) * (1.0 - 1e-6))
            & (l <= np.minimum(o, c) * (1.0 + 1e-6))
            & ((h / l) - 1.0 <= MAX_RANGE)
            & np.isfinite(ask) & (ask > 0)
            & (np.abs(ask / c - 1.0) <= MAX_ASK_GAP)
            & np.isfinite(sp) & (sp >= 0)
            & ((sp / c) * 1e4 <= MAX_SPREAD_BPS)
        )
    # filtre de saut : compare au dernier close valide, symbole par symbole.
    # Après 3 rejets consécutifs (mouvement persistant, pas un print isolé), on
    # ré-ancre sur le close courant (règle pré-enregistrée).
    valid = np.zeros(len(p), dtype=bool)
    last_valid = {}
    rejects = {}
    for i in range(len(p)):
        sym = p.at[i, "symbol"]
        if not basic[i]:
            continue
        lv = last_valid.get(sym)
        if lv is None or abs(c[i] / lv - 1.0) <= MAX_ABS_RET:
            valid[i] = True
            last_valid[sym] = c[i]
            rejects[sym] = 0
        else:
            rejects[sym] = rejects.get(sym, 0) + 1
            if rejects[sym] >= 3:
                valid[i] = True
                last_valid[sym] = c[i]
                rejects[sym] = 0
    p["valid"] = valid
    p["close_clean"] = np.where(valid, c, np.nan)
    p["spread_bps"] = np.where(valid, sp / c * 1e4, np.nan)
    return p


@dataclass
class DataBundle:
    panel: pd.DataFrame
    dates: pd.DatetimeIndex
    symbols: list[str]
    close: pd.DataFrame        # close valide, NaN sinon (pas de ffill)
    close_ff: pd.DataFrame     # close ffilled (rendements, signaux)
    spread_bps: pd.DataFrame   # spread bps sur barres valides (NaN sinon)
    spread_ff: pd.DataFrame    # spread ffilled (coûts)
    valid: pd.DataFrame        # bool
    volume: pd.DataFrame
    static_keep: pd.Series     # écran de qualité / coût sur DEV
    eligible: pd.DataFrame     # univers causal à chaque date


def pivot(df: pd.DataFrame, col: str) -> pd.DataFrame:
    m = df.pivot(index="ts", columns="symbol", values=col)
    return m.sort_index().sort_index(axis=1)


def build_bundle(panel: pd.DataFrame) -> DataBundle:
    p = clean_bars(panel)
    dates = pd.DatetimeIndex(sorted(p["ts"].unique()))
    symbols = sorted(p["symbol"].unique())
    close = pivot(p, "close_clean").reindex(index=dates, columns=symbols)
    valid = (pivot(p.assign(_v=p["valid"].astype(float)), "_v")
             .reindex(index=dates, columns=symbols).fillna(0.0) > 0.5)
    spread_bps = pivot(p, "spread_bps").reindex(index=dates, columns=symbols)
    volume = pivot(p, "volume").reindex(index=dates, columns=symbols)
    close_ff = close.ffill()
    spread_ff = spread_bps.ffill()

    # rendements sur closes ffilled (0 sur jour manquant/invalide)
    rets = close_ff.pct_change(fill_method=None)
    rets = rets.where(np.isfinite(rets), 0.0)

    # écran statique (DEV uniquement) : qualité de données + coût + vol
    n_rows_sym = p.groupby("symbol").size().reindex(symbols).astype(float)
    n_valid = valid.sum(axis=0).astype(float)
    invalid_frac = 1.0 - n_valid / n_rows_sym
    med_spread = spread_bps.median(axis=0, skipna=True)
    vol = rets.std(axis=0, ddof=1) * np.sqrt(252.0)
    static_keep = (
        (n_valid >= MIN_VALID_BARS)
        & (invalid_frac <= MAX_INVALID_FRAC)
        & (med_spread <= MAX_MED_SPREAD_BPS)
        & (vol >= VOL_FLOOR_STATIC)
        & (vol <= VOL_CAP_STATIC)
    )
    static_keep = static_keep.fillna(False)

    # univers causal date par date : barre valide, historique >= 253 barres valides,
    # médiane glissante 252 j du spread <= 10 bps
    cum_valid = valid.cumsum(axis=0)
    roll_spread = spread_bps.rolling(ROLL_SPREAD_WINDOW, min_periods=ROLL_SPREAD_MIN).median()
    eligible = (
        valid
        & (cum_valid >= MIN_HISTORY)
        & (roll_spread <= MAX_MED_SPREAD_BPS)
    )
    eligible = eligible & static_keep.reindex(symbols).fillna(False).to_numpy()
    eligible = eligible.fillna(False)

    return DataBundle(
        panel=p, dates=dates, symbols=symbols, close=close, close_ff=close_ff,
        spread_bps=spread_bps, spread_ff=spread_ff, valid=valid, volume=volume,
        static_keep=static_keep, eligible=eligible,
    )


def load_bundle(store_root: str = DEFAULT_STORE) -> DataBundle:
    return build_bundle(load_dev_panel(store_root))


def daily_returns(bundle: DataBundle) -> pd.DataFrame:
    r = bundle.close_ff.pct_change(fill_method=None)
    return r.where(np.isfinite(r), 0.0)
