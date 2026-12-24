"""A2 CGAT — données en tenseur (dates × 25 instruments × features), z-score cross-section ±3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from socle.config import DEV_END

ROOT = Path(__file__).resolve().parents[3]
HORIZONS: dict[str, tuple[int, ...]] = {"1h": (1, 4, 8, 24), "4h": (1, 2, 6, 12)}


@dataclass
class Panel3D:
    tf: str
    feat_cols: list[str]
    dates: np.ndarray  # (D,) datetime64[ns] naïf UTC
    symbols: list[str]
    X: np.ndarray  # (D, S, F) float32 normalisé
    M: np.ndarray  # (D, S) bool — instrument présent
    Y1: np.ndarray  # (D, S, H) float32
    Y3: np.ndarray  # (D, S, H) int8 (-1 = NaN)
    Y5: np.ndarray  # (D, S, H) float32
    horizons: tuple[int, ...]


def load_panel3d(tf: str, root: Path = ROOT) -> Panel3D:
    """Charge features + labels tronqués à DEV_END en tenseur (dates, instruments, features)."""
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
    ts_n = f["ts"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    dates, inv = np.unique(ts_n, return_inverse=True)
    symbols = sorted(f["symbol"].unique().tolist())
    sidx = {s: i for i, s in enumerate(symbols)}
    sym_ids = f["symbol"].map(sidx).to_numpy()

    D, S, F = len(dates), len(symbols), len(feat_cols)
    X = np.zeros((D, S, F), dtype=np.float32)
    M = np.zeros((D, S), dtype=bool)
    X[inv, sym_ids] = f[feat_cols].to_numpy(dtype=np.float32)
    M[inv, sym_ids] = True

    # normalisation z cross-section par date, winsorisée ±3, NaN -> 0 (chunks pour la mémoire)
    CH = 4096
    for a in range(0, D, CH):
        b = min(a + CH, D)
        xb = np.where(M[a:b, :, None], X[a:b], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.nanmean(xb, axis=1, keepdims=True)
            sd = np.nanstd(xb, axis=1, keepdims=True)
            z = (xb - mu) / np.where(sd > 0, sd, np.nan)
        z = np.clip(z, -3.0, 3.0)
        X[a:b] = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    H = len(HORIZONS[tf])
    Y1 = np.full((D, S, H), np.nan, dtype=np.float32)
    Y1[inv, sym_ids] = lab[[f"l1_{h}" for h in HORIZONS[tf]]].to_numpy(dtype=np.float32)
    l3raw = lab[[f"l3_{h}" for h in HORIZONS[tf]]].to_numpy(dtype=np.float32)
    Y3 = np.full((D, S, H), -1, dtype=np.int8)
    Y3[inv, sym_ids] = np.where(np.isnan(l3raw), -1.0, l3raw + 1.0).astype(np.int8)
    Y5 = np.full((D, S, H), np.nan, dtype=np.float32)
    Y5[inv, sym_ids] = lab[[f"l5_{h}" for h in HORIZONS[tf]]].to_numpy(dtype=np.float32)

    return Panel3D(tf, feat_cols, dates, symbols, X, M, Y1, Y3, Y5, HORIZONS[tf])


def weights_from_dense(
    sample_dates: np.ndarray, symbols: list[str], scores: np.ndarray, mask: np.ndarray
) -> pd.DataFrame:
    """Scores (D_s, S) + masque présence -> poids dollar-neutres |w|₁ = 1 (0 si absent)."""
    sc = np.where(mask, scores, np.nan).astype(np.float64)
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(sc, axis=1, keepdims=True)
        Z = sc - mu
        den = np.nansum(np.abs(Z), axis=1, keepdims=True)
    W = np.where(den > 0, Z / np.where(den > 0, den, 1.0), 0.0)
    W = np.nan_to_num(W, nan=0.0)
    return pd.DataFrame(W, index=pd.DatetimeIndex(sample_dates), columns=symbols)
