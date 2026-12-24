"""Diagnostics OROCHI v2 — utilitaires communs.

RÈGLE : tout est calculé sur DEV uniquement (ts ≤ DEV_END = 2021-12-31).
Le hold-out (2022-01-01 → 2026-12-18) n'est jamais chargé ni lu.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.config import BARS_PER_YEAR, DEV_END  # noqa: E402

OUT = ROOT / "reports" / "diag"

EXT_H: dict[str, tuple[int, ...]] = {"1h": (1, 4, 8, 24, 48, 120, 240), "4h": (1, 2, 6, 12, 30, 60)}
SIGMA_W: dict[str, int] = {"1h": 96, "4h": 24}


def ensure_out() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def load_panel_dev(tf: str) -> pd.DataFrame:
    p = pd.read_parquet(
        ROOT / f"data/panels/fx_{tf}.parquet", columns=["ts", "symbol", "close", "high", "low", "spread_bps"]
    )
    p = p[p["ts"] <= DEV_END].copy()
    p["ts"] = p["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    return p.sort_values(["symbol", "ts"]).reset_index(drop=True)


def load_features_dev(tf: str, normalize: bool = True) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Features brutes du parquet (DEV) ; si normalize : z-score cross-section ±3, NaN→0 (comme les datasets)."""
    f = pd.read_parquet(ROOT / f"data/features/fx_{tf}_features.parquet")
    f = f[f["ts"] <= DEV_END].sort_values(["ts", "symbol"]).reset_index(drop=True)
    f["ts"] = f["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    cols = [c for c in f.columns if c not in ("ts", "symbol")]
    X = f[cols].to_numpy(np.float32)
    if normalize:
        g = f.groupby("ts", sort=False)[cols]
        mu = g.transform("mean").to_numpy(np.float32)
        sd = g.transform("std").to_numpy(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (X - mu) / np.where(sd > 0, sd, np.nan)
        z = np.clip(z, -3.0, 3.0)
        X = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return f[["ts", "symbol"]], cols, X


def _sym_labels(
    g: pd.DataFrame, sigma_w: int, hs: tuple[int, ...], floor_q: float, sigma: np.ndarray
) -> pd.DataFrame:
    """Labels d'un symbole à partir de σ déjà calculée (par symbole)."""
    g = g.sort_values("ts")
    c = g["close"].to_numpy(dtype=float)
    hh = g["high"].to_numpy(dtype=float)
    ll = g["low"].to_numpy(dtype=float)
    n = len(c)
    out: dict[str, object] = {"ts": g["ts"].to_numpy(), "symbol": g["symbol"].iloc[0]}
    sig = np.asarray(sigma, dtype=float)
    floor = np.nanquantile(sig, floor_q) if np.isfinite(sig).any() else np.nan
    sig_fl = np.maximum(sig, floor)
    out["sigma"] = sig
    out["sigma_floor"] = sig_fl
    for h in hs:
        fwd = np.full(n, np.nan)
        if h < n:
            fwd[: n - h] = c[h:] / c[: n - h] - 1.0
        sq = sig_fl * np.sqrt(h)
        out[f"l1_{h}"] = fwd / sq
        upper = c * (1.0 + 1.5 * sq)
        lower = c * (1.0 - 1.5 * sq)
        ev = np.zeros(n, dtype=np.int8)
        done = np.zeros(n, dtype=bool)
        for j in range(1, h + 1):
            hu = np.zeros(n, dtype=bool)
            hl = np.zeros(n, dtype=bool)
            hu[: n - j] = hh[j:] >= upper[: n - j]
            hl[: n - j] = ll[j:] <= lower[: n - j]
            new = (~done) & (hu | hl)
            ev[new & hu & ~hl] = 1
            ev[new & hl & ~hu] = -1
            done |= new
        valid = (~np.isnan(sq)) & (~np.isnan(fwd))
        out[f"l3_{h}"] = np.where(valid, ev.astype(float), np.nan)
    return pd.DataFrame(out)


def build_labels_ext(tf: str, hs: tuple[int, ...] | None = None, floor_q: float = 0.10) -> pd.DataFrame:
    """Labels étendus DEV avec plancher de volatilité par symbole (q10) : l1_h, l3_h, l1cs_h."""
    hs = tuple(hs) if hs is not None else EXT_H[tf]
    p = load_panel_dev(tf)
    w = SIGMA_W[tf]
    parts = []
    for _, g in p.groupby("symbol", sort=True):
        g = g.sort_values("ts").reset_index(drop=True)
        ret1 = np.full(len(g), np.nan)
        c = g["close"].to_numpy(dtype=float)
        ret1[1:] = c[1:] / c[:-1] - 1.0
        sigma = pd.Series(ret1).rolling(w, min_periods=w).std(ddof=1).to_numpy()
        parts.append(_sym_labels(g, w, hs, floor_q, sigma))
    df = pd.concat(parts, ignore_index=True)
    mi = pd.MultiIndex.from_frame(df[["ts", "symbol"]])
    for h in hs:
        wdf = df.pivot(index="ts", columns="symbol", values=f"l1_{h}")
        cs = wdf.sub(wdf.mean(axis=1), axis=0).stack().reindex(mi).to_numpy()
        df[f"l1cs_{h}"] = cs
    return df.sort_values(["ts", "symbol"]).reset_index(drop=True)


def spearman_mat(X: np.ndarray, y: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Spearman de chaque colonne de X avec y (calculé par rangs, Pearson sur rangs)."""
    if valid is not None:
        X = X[valid]
        y = y[valid]
    n = len(y)
    if n < 50:
        return np.full(X.shape[1], np.nan)
    from scipy.stats import rankdata

    rx = np.apply_along_axis(rankdata, 0, X).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rx -= rx.mean(axis=0)
    ry -= ry.mean()
    den = np.sqrt((rx**2).sum(axis=0) * (ry**2).sum())
    return np.where(den > 0, (rx.T @ ry) / den, np.nan)
