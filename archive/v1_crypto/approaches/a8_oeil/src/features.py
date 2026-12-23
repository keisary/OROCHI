"""A8 — features order-flow sur klines intraday 5m (fonctions pures, sans look-ahead).

Convention : une barre 5m d'horodatage ``ts`` couvre [ts, ts+5min) et cloture a ts+5min.
Les features du jour ``d`` (UTC) utilisent uniquement les barres de ``d`` et les jours
anterieurs ; elles sont donc disponibles a la cloture quotidienne de ``d`` et servent a
construire les poids ``w_d`` appliques au rendement ``d -> d+1`` (convention du moteur).

Fenetres (1 barre = 5 min) : 1b=5m, 4b=20m, 12b=1h, 48b=4h, 288b=1 jour.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BAR_MS = 300_000
BARS_PER_DAY = 288
FEATURE_COLS = [
    "tbr_1d", "imb_1b", "imb_4b", "imb_12b", "imb_4h", "imb_1d", "imb_3d",
    "cvd_z", "cvd3_z", "qvol_z", "trades_z", "avg_trade_z",
    "range_1d", "range_4h", "close_vwap_1d", "close_vwap_4h",
    "mom_1h", "mom_4h", "mom_1d", "rv_z", "ret_1d",
]


def normalize_bars(bars: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """Trie/dedoublonne et complete la grille 5m (prix ffilles, volumes = 0)."""
    b = bars.copy()
    b["ts"] = pd.to_datetime(b["ts"], utc=True)
    b = b.drop_duplicates("ts").sort_values("ts").set_index("ts")
    if b.empty:
        return b
    full = pd.date_range(b.index.min().floor(freq), b.index.max().floor(freq), freq=freq)
    b = b.reindex(full)
    for c in ("open", "high", "low", "close"):
        b[c] = b[c].ffill().bfill()
    for c in ("volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"):
        b[c] = b[c].fillna(0.0).astype("float64")
    b.index.name = "ts"
    return b


def _tz(s: pd.Series, window: int = 30, min_periods: int = 20) -> pd.Series:
    """z-score temporel causal : fenetre glissante *anterieure* (shift 1)."""
    ref = s.shift(1)
    mu = ref.rolling(window, min_periods=min_periods).mean()
    sd = ref.rolling(window, min_periods=min_periods).std()
    return (s - mu) / sd.replace(0.0, np.nan)


def daily_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Features journalieres (index = jour UTC 00:00) pour UN symbole.

    Entree : klines 5m (colonnes ts, open, high, low, close, volume, quote_volume,
    trades, taker_buy_base, taker_buy_quote). Sortie : DataFrame index jour, colonnes
    FEATURE_COLS. Aucune valeur de jour > d n'entre dans la ligne d.
    """
    b = normalize_bars(bars)
    if b.empty:
        return pd.DataFrame(columns=FEATURE_COLS)
    vol = b["volume"].clip(lower=0.0)
    tbb = b["taker_buy_base"].clip(lower=0.0)
    qv = b["quote_volume"].clip(lower=0.0)
    delta = 2.0 * tbb - vol  # taker buy - taker sell (base)
    b["_delta"] = delta
    b["_vol"] = vol
    b["_tbb"] = tbb
    b["_qv"] = qv
    b["_logret"] = np.log(b["close"]).diff()
    day = b.index.floor("D")

    g = b.groupby(day)
    out = pd.DataFrame(index=g.size().index)
    out.index.name = "ts"

    day_vol = g["_vol"].sum()
    day_tbb = g["_tbb"].sum()
    day_qv = g["_qv"].sum()
    day_tr = g["trades"].sum()
    day_high = g["high"].max()
    day_low = g["low"].min()
    day_close = g["close"].last()
    day_open = g["open"].first()

    # --- ratios taker (bornes [0,1]) et imbalances multi-fenetres ---
    tbr = day_tbb / day_vol.replace(0.0, np.nan)
    out["tbr_1d"] = tbr
    out["imb_1d"] = (2.0 * day_tbb - day_vol) / day_vol.replace(0.0, np.nan)

    for w, name in ((1, "imb_1b"), (4, "imb_4b"), (12, "imb_12b"), (48, "imb_4h")):
        rs = b["_delta"].rolling(w, min_periods=w).sum()
        rv = b["_vol"].rolling(w, min_periods=w).sum()
        s = (rs / rv.replace(0.0, np.nan)).groupby(day).last()
        out[name] = s

    # --- CVD et sa version 3 jours, normalises par volatilite passee ---
    cvd = day_tbb - (day_vol - day_tbb)  # = sum delta
    cvd3 = cvd.rolling(3, min_periods=3).sum()
    out["cvd_z"] = cvd / cvd.shift(1).rolling(30, min_periods=20).std().replace(0.0, np.nan)
    out["cvd3_z"] = cvd3 / cvd3.shift(1).rolling(30, min_periods=20).std().replace(0.0, np.nan)
    vol3 = day_vol.rolling(3, min_periods=3).sum()
    d3 = (day_tbb - (day_vol - day_tbb)).rolling(3, min_periods=3).sum()
    out["imb_3d"] = d3 / vol3.replace(0.0, np.nan)

    # --- activite : volume quote, nombre de trades, taille moyenne de trade ---
    out["qvol_z"] = _tz(np.log(day_qv.clip(lower=1.0)))
    out["trades_z"] = _tz(np.log(day_tr.clip(lower=1.0)))
    out["avg_trade_z"] = _tz(np.log((day_vol / day_tr.replace(0, np.nan)).clip(lower=1e-12)))

    # --- range, position vs VWAP ---
    out["range_1d"] = (day_high - day_low) / day_close.replace(0.0, np.nan)
    out["close_vwap_1d"] = day_close / (day_qv / day_vol.replace(0.0, np.nan)).replace(0.0, np.nan) - 1.0
    hi48 = b["high"].rolling(48, min_periods=48).max().groupby(day).last()
    lo48 = b["low"].rolling(48, min_periods=48).min().groupby(day).last()
    out["range_4h"] = (hi48 - lo48) / day_close.replace(0.0, np.nan)
    qv48 = b["_qv"].rolling(48, min_periods=48).sum().groupby(day).last()
    v48 = b["_vol"].rolling(48, min_periods=48).sum().groupby(day).last()
    out["close_vwap_4h"] = day_close / (qv48 / v48.replace(0.0, np.nan)).replace(0.0, np.nan) - 1.0

    # --- momentum 1h / 4h (barre de cloture du jour vs N barres avant) / 1j ---
    last_close = b["close"].groupby(day).last()
    for w, name in ((12, "mom_1h"), (48, "mom_4h")):
        prev = b["close"].shift(w).groupby(day).last()
        out[name] = last_close / prev.replace(0.0, np.nan) - 1.0
    out["ret_1d"] = last_close.pct_change()
    out["mom_1d"] = out["ret_1d"]

    # --- volatilite realisee intraday (z-score temporel) ---
    rv = g["_logret"].std()
    out["rv_z"] = _tz(np.log(rv.clip(lower=1e-12)))

    # normalise l'index : jour UTC a 00:00
    out.index = pd.DatetimeIndex(out.index).tz_localize("UTC") if out.index.tz is None else out.index
    return out[FEATURE_COLS]


def manifest_symbols(out_root: str | Path) -> list[str] | None:
    mp = Path(out_root) / "MANIFEST.json"
    if not mp.exists():
        return None
    try:
        js = json.loads(mp.read_text(encoding="utf-8"))
        syms = list(js.get("a8_intraday", {}).get("symbols", {}).keys())
        return syms or None
    except Exception:  # noqa: BLE001
        return None


def build_daily_panel(bars_dir: str | Path, symbols: list[str] | None = None,
                      cache: str | Path | None = None) -> pd.DataFrame:
    """Panneau long (ts, symbol, *features) construit depuis bars5m/<SYM>.parquet."""
    bars_dir = Path(bars_dir)
    cache_path = Path(cache) if cache else None
    out_symbols = symbols
    if cache_path is not None and cache_path.exists() and out_symbols is None:
        df = pd.read_parquet(cache_path)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df
    files = sorted(bars_dir.glob("*.parquet"))
    if symbols is None:
        symbols = manifest_symbols(bars_dir.parent)
    if symbols is not None:
        want = set(symbols)
        files = [f for f in files if f.stem in want]
    if len(files) == 0:
        raise FileNotFoundError(f"aucune barre 5m dans {bars_dir}")
    parts = []
    for f in files:
        b = pd.read_parquet(f)
        df = daily_features(b)
        if df.empty:
            continue
        df = df.copy()
        df["symbol"] = f.stem
        parts.append(df.reset_index())
    if not parts:
        raise FileNotFoundError(f"aucune barre 5m dans {bars_dir}")
    panel = pd.concat(parts, ignore_index=True).sort_values(["ts", "symbol"]).reset_index(drop=True)
    if cache_path is not None and out_symbols is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(cache_path, index=False)
    return panel


def feature_frames(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{feature: DataFrame index=ts, colonnes=symbol} depuis le panneau long."""
    out: dict[str, pd.DataFrame] = {}
    for c in FEATURE_COLS:
        if c in panel.columns:
            out[c] = (panel.pivot_table(index="ts", columns="symbol", values=c, aggfunc="last")
                      .sort_index().astype(float))
    return out
