"""DUKA1H — chargement DEV, nettoyage des barres 1h, spread proxy, matrices larges.

RÈGLE ABSOLUE : le panel 1h est tronqué à ts <= 2020-12-31 23:59:59Z dès la lecture.
Le hold-out 2021-01-01 -> 2026-12-18 n'est jamais lu (ni features, ni labels, ni spread).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from socle.data.store import PanelStore

from .config import (
    DEFAULT_STORE, DEV_END, DEV_END_TS, DEV_START, JUMP_REANCHOR, MAX_ABS_RET, MAX_RANGE,
)


@dataclass
class WidePanel:
    ts: pd.DatetimeIndex          # grille horaire UTC (union des timestamps DEV)
    symbols: list[str]
    close_ff: pd.DataFrame        # close valide ffillé (NaN si aucune barre encore)
    open_: pd.DataFrame           # open brut (NaN si barre absente)
    ret: pd.DataFrame             # rendement horaire close->close (0 sur barre invalide/manquante)
    valid: pd.DataFrame           # barre valide (bool)
    spread_bps: pd.Series         # spread proxy médian DEV (bps), NaN si absent
    n_rows: int


def load_dev_panel(store_root: str = DEFAULT_STORE) -> pd.DataFrame:
    """Lit duka_1h et le tronque à DEV. Lève une erreur si une date > DEV_END existe."""
    p = PanelStore(store_root).read_panel("duka_1h", end=f"{DEV_END} 23:59:59")
    p["ts"] = pd.to_datetime(p["ts"], utc=True)
    if len(p) and p["ts"].max() > DEV_END_TS:
        raise AssertionError("panel DEV contient des dates > 2020-12-31")
    for col in ("open", "high", "low", "close", "volume"):
        p[col] = pd.to_numeric(p[col], errors="coerce").astype(float)
    p = p.sort_values(["symbol", "ts"]).reset_index(drop=True)
    return p


def clean_bars(panel: pd.DataFrame) -> pd.DataFrame:
    """Ajoute ``valid`` (bool) et ``close_clean`` (NaN si barre invalide).

    Règle pré-enregistrée : OHLC finis > 0, high >= low, high >= max(o,c)(1-1e-6),
    low <= min(o,c)(1+1e-6), high/low-1 <= 50 %, puis |close/last_valid-1| <= 20 %
    (ré-ancrage après 3 rejets consécutifs). 100 % causal (boucle vers l'avant).
    """
    p = panel.sort_values(["symbol", "ts"]).reset_index(drop=True).copy()
    o = p["open"].to_numpy(float)
    h = p["high"].to_numpy(float)
    l = p["low"].to_numpy(float)
    c = p["close"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        basic = (
            np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
            & (o > 0) & (h > 0) & (l > 0) & (c > 0)
            & (h >= l)
            & (h >= np.maximum(o, c) * (1.0 - 1e-6))
            & (l <= np.minimum(o, c) * (1.0 + 1e-6))
            & ((h / l) - 1.0 <= MAX_RANGE)
        )
    syms = p["symbol"].to_numpy()
    valid = np.zeros(len(p), dtype=bool)
    last_valid: dict[str, float] = {}
    rejects: dict[str, int] = {}
    for i in range(len(p)):
        if not basic[i]:
            continue
        s = syms[i]
        lv = last_valid.get(s)
        if lv is None or abs(c[i] / lv - 1.0) <= MAX_ABS_RET:
            valid[i] = True
            last_valid[s] = c[i]
            rejects[s] = 0
        else:
            rejects[s] = rejects.get(s, 0) + 1
            if rejects[s] >= JUMP_REANCHOR:
                valid[i] = True
                last_valid[s] = c[i]
                rejects[s] = 0
    p["valid"] = valid
    p["close_clean"] = np.where(valid, c, np.nan)
    return p


def load_spread_proxy(store_root: str = DEFAULT_STORE) -> pd.Series:
    """Spread proxy : médiane DEV de spread/close*1e4 dans duka_1d (lu jusqu'à DEV_END)."""
    d = PanelStore(store_root).read_panel("duka_1d", start=DEV_START, end=DEV_END)
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    if len(d) and d["ts"].max() > DEV_END_TS:
        raise AssertionError("panel daily DEV contient des dates > 2020-12-31")
    for col in ("close", "spread"):
        d[col] = pd.to_numeric(d[col], errors="coerce").astype(float)
    sb = d["spread"] / d["close"] * 1e4
    ok = np.isfinite(sb) & (sb > 0) & (d["close"] > 0)
    med = sb[ok].groupby(d.loc[ok, "symbol"]).median()
    return med.sort_index()


def build_wide(panel: pd.DataFrame, spread_bps: pd.Series | None = None) -> WidePanel:
    p = clean_bars(panel)
    ts = pd.DatetimeIndex(sorted(p["ts"].unique()))
    symbols = sorted(p["symbol"].unique())
    close_nan = p.pivot(index="ts", columns="symbol", values="close_clean").reindex(index=ts, columns=symbols)
    open_raw = p.pivot(index="ts", columns="symbol", values="open").reindex(index=ts, columns=symbols)
    valid = (p.assign(_v=p["valid"].astype(float)).pivot(index="ts", columns="symbol", values="_v")
             .reindex(index=ts, columns=symbols).fillna(0.0) > 0.5)
    close_ff = close_nan.ffill()
    ret = close_ff.pct_change(fill_method=None)
    ret = ret.where(np.isfinite(ret), 0.0)
    if spread_bps is None:
        spread_bps = pd.Series(dtype=float)
    return WidePanel(ts=ts, symbols=list(symbols), close_ff=close_ff, open_=open_raw, ret=ret,
                     valid=valid, spread_bps=spread_bps.reindex(symbols), n_rows=len(p))


def load_wide(store_root: str = DEFAULT_STORE) -> WidePanel:
    return build_wide(load_dev_panel(store_root), load_spread_proxy(store_root))


def daily_close(wide: WidePanel, anchor_hour: int = 22) -> pd.DataFrame:
    """Close de la dernière barre dont la FIN <= anchor_hour:00 UTC, par date UTC.

    Index = dates UTC (jour calendaire), colonnes = symboles. Causal (aucune donnée
    postérieure à l'ancre). Les jours sans barre sont ffilled.
    """
    end = wide.ts + pd.Timedelta(hours=1)
    midnight = pd.DatetimeIndex(wide.ts.tz_convert("UTC").date).tz_localize("UTC")
    keep = (end - midnight) <= pd.Timedelta(hours=anchor_hour)
    ts = wide.ts[keep]
    sub = wide.close_ff.loc[ts]
    dates = pd.DatetimeIndex(ts.tz_convert("UTC").date)
    out = sub.groupby(dates).last()
    out.index = pd.to_datetime(out.index).tz_localize("UTC")
    return out.sort_index().ffill()
