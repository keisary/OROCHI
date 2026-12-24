"""A1 MHTN — données : panneau DEV normalisé (z-score cross-section par date, winsorisé ±3),
échantillonnage sur la grille des dates globales, fenêtres causales de longueur T."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from socle.config import DEV_END

ROOT = Path(__file__).resolve().parents[3]
HORIZONS: dict[str, tuple[int, ...]] = {"1h": (1, 4, 8, 24), "4h": (1, 2, 6, 12)}


@dataclass
class Panel:
    tf: str
    feat_cols: list[str]
    dates: np.ndarray  # (D,) datetime64[ns] naïf UTC
    symbols: list[str]
    ts: dict[str, np.ndarray]  # (n_s,) datetime64[ns]
    X: dict[str, np.ndarray]  # (n_s, F) float32 normalisé
    Y1: dict[str, np.ndarray]  # (n_s, H) float32
    Y3: dict[str, np.ndarray]  # (n_s, H) int8, -1 = NaN
    Y5: dict[str, np.ndarray]  # (n_s, H) float32
    horizons: tuple[int, ...]


def _naive_utc(ts: pd.Series) -> np.ndarray:
    return ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()


def load_panel(tf: str, root: Path = ROOT) -> Panel:
    """Charge features + labels tronqués à DEV_END et normalise les features."""
    f = pd.read_parquet(root / f"data/features/fx_{tf}_features.parquet")
    f = f[f["ts"] <= DEV_END].sort_values(["ts", "symbol"]).reset_index(drop=True)
    lab = pd.read_parquet(root / f"data/labels/fx_{tf}_labels.parquet")
    lab = lab[lab["ts"] <= DEV_END].sort_values(["ts", "symbol"]).reset_index(drop=True)
    if (
        len(lab) != len(f)
        or not (lab["ts"].to_numpy() == f["ts"].to_numpy()).all()
        or not (lab["symbol"].to_numpy() == f["symbol"].to_numpy()).all()
    ):
        raise ValueError("features et labels désalignés")

    feat_cols = [c for c in f.columns if c not in ("ts", "symbol")]
    X = f[feat_cols].to_numpy(dtype=np.float32)
    g = f.groupby("ts", sort=False)[feat_cols]
    mu = g.transform("mean").to_numpy(dtype=np.float32)
    sd = g.transform("std").to_numpy(dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (X - mu) / np.where(sd > 0, sd, np.nan)
    z = np.clip(z, -3.0, 3.0)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    ts_n = _naive_utc(f["ts"])
    dates = np.unique(ts_n)
    symbols = sorted(f["symbol"].unique().tolist())
    horizons = HORIZONS[tf]

    l1cols = [f"l1_{h}" for h in horizons]
    l3cols = [f"l3_{h}" for h in horizons]
    l5cols = [f"l5_{h}" for h in horizons]
    Y1a = lab[l1cols].to_numpy(dtype=np.float32)
    Y3raw = lab[l3cols].to_numpy(dtype=np.float32)
    Y3a = np.where(np.isnan(Y3raw), -1.0, Y3raw + 1.0).astype(np.int8)
    Y5a = lab[l5cols].to_numpy(dtype=np.float32)

    sym = f["symbol"].to_numpy()
    ts_d, X_d, Y1_d, Y3_d, Y5_d = {}, {}, {}, {}, {}
    for s in symbols:
        m = sym == s
        ts_d[s] = ts_n[m]
        X_d[s] = z[m]
        Y1_d[s] = Y1a[m]
        Y3_d[s] = Y3a[m]
        Y5_d[s] = Y5a[m]
    return Panel(tf, feat_cols, dates, symbols, ts_d, X_d, Y1_d, Y3_d, Y5_d, horizons)


@dataclass
class Samples:
    X: np.ndarray  # (N, T, F) float32
    sym: np.ndarray  # (N,) int
    d: np.ndarray  # (N,) int (index dans sample_dates)
    Y1: np.ndarray  # (N, H) float32
    Y3: np.ndarray  # (N, H) int8
    Y5: np.ndarray  # (N, H) float32


def build_samples(panel: Panel, sample_dates: np.ndarray, T: int) -> Samples:
    """Fenêtres causales [i−T+1 … i] pour chaque (date d'échantillon, symbole présent)."""
    sample_dates = np.asarray(sample_dates, dtype="datetime64[ns]")
    Xl, sl, dl, y1l, y3l, y5l = [], [], [], [], [], []
    for si, s in enumerate(panel.symbols):
        ts_s = panel.ts[s]
        n = len(ts_s)
        xs = panel.X[s]
        if n < T:
            continue
        pos = np.searchsorted(ts_s, sample_dates)
        posc = np.minimum(pos, n - 1)
        ok = (pos < n) & (ts_s[posc] == sample_dates) & (posc >= T - 1)
        di = np.where(ok)[0]
        if len(di) == 0:
            continue
        pi = posc[di]
        w = np.lib.stride_tricks.sliding_window_view(xs, T, axis=0)  # (n−T+1, F, T)
        Xw = np.ascontiguousarray(w[pi - (T - 1)].transpose(0, 2, 1))
        Xl.append(Xw)
        sl.append(np.full(len(di), si, dtype=np.int32))
        dl.append(di.astype(np.int32))
        y1l.append(panel.Y1[s][pi])
        y3l.append(panel.Y3[s][pi])
        y5l.append(panel.Y5[s][pi])
    if not Xl:
        F = panel.X[panel.symbols[0]].shape[1]
        H = len(panel.horizons)
        return Samples(
            np.zeros((0, T, F), np.float32),
            np.zeros(0, np.int32),
            np.zeros(0, np.int32),
            np.zeros((0, H), np.float32),
            np.zeros((0, H), np.int8),
            np.zeros((0, H), np.float32),
        )
    return Samples(
        np.concatenate(Xl),
        np.concatenate(sl),
        np.concatenate(dl),
        np.concatenate(y1l),
        np.concatenate(y3l),
        np.concatenate(y5l),
    )


def weights_from_scores(
    sample_dates: np.ndarray, symbols: list[str], d: np.ndarray, sym: np.ndarray, scores: np.ndarray
) -> pd.DataFrame:
    """Score cross-section → poids dollar-neutres |w|₁ = 1 (NaN si pas de score)."""
    D, S = len(sample_dates), len(symbols)
    M = np.full((D, S), np.nan, dtype=np.float64)
    M[d, sym] = scores
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(M, axis=1, keepdims=True)
        Z = M - mu
        den = np.nansum(np.abs(Z), axis=1, keepdims=True)
    W = np.where(den > 0, Z / np.where(den > 0, den, 1.0), 0.0)
    W = np.nan_to_num(W, nan=0.0)
    return pd.DataFrame(W, index=pd.DatetimeIndex(sample_dates), columns=symbols)
