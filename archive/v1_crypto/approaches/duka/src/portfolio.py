"""Construction des poids DUKA : risque inversé à la vol, vol targeting, plafonds, bande."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import DataBundle, daily_returns
from .signals import PERIODS, ewma_vol


@dataclass
class PortfolioConfig:
    target_vol: float = 0.10
    vol_span: int = 63
    vol_min_periods: int = 42
    vol_floor: float = 0.04
    vol_cap: float = 0.80
    cov_window: int = 63
    scale_mode: str = "cov"      # "cov" (corrélations) | "diag" (vol seule) | "const"
    k_const: float = 1.0
    w_cap: float = 0.08
    gross_cap: float = 3.0
    band: float = 0.5           # en unités de 1 / band_nref
    band_nref: int = 50
    rebalance_every: int = 1
    hold_days: int = 10
    max_k: float = 50.0


def raw_risk_weights(signals: pd.DataFrame, sigma: pd.DataFrame,
                     w_cap: float | None = None) -> pd.DataFrame:
    raw = signals / sigma
    if w_cap is not None:
        raw = raw.clip(-float(w_cap), float(w_cap))
    return raw


def compute_scales(rets: pd.DataFrame, raw: pd.DataFrame, eligible: pd.DataFrame,
                   cfg: PortfolioConfig) -> np.ndarray:
    """k_t tel que sqrt((k u)' Sigma (k u)) = target_vol (Sigma EWMA implicite = sample 63 j)."""
    R = rets.to_numpy(dtype=float)
    U = raw.to_numpy(dtype=float)
    E = eligible.to_numpy(dtype=bool)
    T = R.shape[0]
    k = np.zeros(T)
    w = int(cfg.cov_window)
    for t in range(T):
        cols = np.where(E[t])[0]
        if len(cols) == 0:
            continue
        u = U[t, cols]
        if not np.any(u):
            continue
        lo = max(0, t - w + 1)
        X = R[lo:t + 1, cols]
        X = X - X.mean(axis=0, keepdims=True)
        S = (X.T @ X) / max(len(X) - 1, 1) * float(PERIODS)
        if cfg.scale_mode == "cov":
            var = float(u @ S @ u)
        elif cfg.scale_mode == "diag":
            var = float(np.sum((u * np.sqrt(np.diag(S))) ** 2))
        else:
            var = float("nan")
        if np.isfinite(var) and var > 1e-14:
            k[t] = min(float(cfg.max_k), float(cfg.target_vol) / np.sqrt(var))
    return k


def build_weights(bundle: DataBundle, signals: pd.DataFrame, cfg: PortfolioConfig,
                  k_override: np.ndarray | None = None,
                  rets: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Retourne (poids après bande, diagnostic)."""
    if rets is None:
        rets = daily_returns(bundle)
    sigma = ewma_vol(rets, span=cfg.vol_span, min_periods=cfg.vol_min_periods,
                     floor=cfg.vol_floor, cap=cfg.vol_cap)
    sig = signals.reindex(index=bundle.dates, columns=bundle.symbols).fillna(0.0)
    raw = (sig / sigma).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if cfg.scale_mode == "const":
        k = np.full(len(bundle.dates), float(cfg.k_const))
    elif k_override is not None:
        k = np.asarray(k_override, dtype=float)
    else:
        k = compute_scales(rets, raw, bundle.eligible, cfg)

    w = raw.mul(k, axis=0)
    if cfg.w_cap is not None and np.isfinite(cfg.w_cap):
        w = w.clip(-float(cfg.w_cap), float(cfg.w_cap))
    gross = w.abs().sum(axis=1)
    if cfg.gross_cap is not None and np.isfinite(cfg.gross_cap):
        scale = (float(cfg.gross_cap) / gross.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
        w = w.mul(scale, axis=0)

    w = w.where(bundle.eligible, 0.0)
    # pas de barre valide -> on gèle le poids jusqu'à hold_days puis on sort
    target = w.where(bundle.valid)
    target = target.ffill(limit=int(cfg.hold_days)).fillna(0.0)
    target = target.reindex(index=bundle.dates, columns=bundle.symbols).fillna(0.0)

    w_band = apply_band(target, band=cfg.band, nref=cfg.band_nref,
                        rebalance_every=cfg.rebalance_every)

    diag = {
        "k": pd.Series(k, index=bundle.dates),
        "avg_gross": float(w_band.abs().sum(axis=1).mean()),
        "avg_k": float(np.mean(k[k > 0])) if np.any(k > 0) else 0.0,
        "median_k_active": float(np.median(k[k > 0])) if np.any(k > 0) else 0.0,
        "max_abs_weight": float(w_band.abs().max().max()) if len(w_band) else 0.0,
        "n_active_mean": float((w_band != 0).sum(axis=1).mean()),
        "target": target,
    }
    return w_band, diag


def apply_band(target: pd.DataFrame, band: float = 0.5, nref: int = 50,
               rebalance_every: int = 1) -> pd.DataFrame:
    """Bande de non-trading : |w* - w| <= band / nref -> on garde w (sauf entrée/sortie totale)."""
    tgt = target.to_numpy(dtype=float)
    T, N = tgt.shape
    out = np.zeros_like(tgt)
    w = np.zeros(N)
    thresh = float(band) / float(nref)
    every = max(int(rebalance_every), 1)
    for t in range(T):
        if t % every == 0:
            cand = tgt[t]
            trade = (
                (np.abs(cand - w) > thresh)
                | ((w == 0.0) & (cand != 0.0))
                | ((cand == 0.0) & (w != 0.0))
            )
            w = np.where(trade, cand, w)
        out[t] = w
    return pd.DataFrame(out, index=target.index, columns=target.columns)
