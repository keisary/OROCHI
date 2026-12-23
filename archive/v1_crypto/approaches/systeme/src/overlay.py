"""Overlay de risque causal : vol targeting, throttle de drawdown, plafond |w_i|, lissage.

Tout est causal : à la date t on n'utilise que les rendements nets réalisés ≤ t−1
(vol réalisée glissante décalée d'1 jour, drawdown courant de l'équité réalisée) pour
choisir l'échelle d'exposition k_t appliquée aux poids cibles de t.

Convention identique au moteur : net_t = Σ w_t·ret_{t→t+1} − frais(turnover_t) − funding_t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def risk_overlay(w_target: pd.DataFrame, closes: pd.DataFrame,
                 funding: pd.DataFrame | None, cost, *,
                 target_vol: float = 0.25, vol_window: int = 30,
                 vol_min_periods: int = 15, vol_floor: float = 0.05,
                 k_max: float = 1.0, dd_soft: float | None = None,
                 dd_hard: float | None = None, dd_floor: float = 0.25,
                 max_weight: float | None = None, smooth_alpha: float | None = None,
                 start_idx: int = 365) -> tuple[pd.DataFrame, dict]:
    """Applique l'overlay aux poids cibles (index = closes.index).

    - vol targeting : k_vol = min(k_max, target_vol / max(vol_hat, vol_floor)),
      vol_hat = std glissante (vol_window) des rendements nets de la stratégie cible
      décalée d'1 jour × √365 ;
    - throttle DD : k_dd = clip((dd_hard − dd)/(dd_hard − dd_soft), dd_floor, 1),
      dd = 1 − équité/pic de l'équité **réalisée** (avant t) ;
    - k = k_vol × k_dd ; avant ``start_idx`` exposition nulle (warm-up vol seulement) ;
    - plafond : |w_i| ≤ max_weight appliqué après scaling (sans renormaliser) ;
    - lissage : w_t = (1−α)·w_{t−1} + α·(k_t·w_target_t) (turnover réduit).
    Retourne (w_out, diagnostic).
    """
    dates = closes.index
    cols = closes.columns
    W = w_target.reindex(index=dates, columns=cols).fillna(0.0).astype(float).to_numpy()
    C = closes.reindex(index=dates, columns=cols).to_numpy(dtype=float)
    R = np.zeros_like(C)
    R[:-1] = C[1:] / C[:-1] - 1.0
    R[~np.isfinite(R)] = 0.0
    F = np.zeros_like(W)
    if funding is not None:
        F = funding.reindex(index=dates, columns=cols).fillna(0.0).astype(float).to_numpy()

    fee_rate = float(getattr(cost, "taker_bps", 0.0) + getattr(cost, "slippage_bps", 0.0)) / 10_000.0

    # rendements nets de la stratégie cible (unité gross) pour estimer la vol
    dW = np.abs(np.diff(W, axis=0)).sum(axis=1)
    dW = np.concatenate([[np.abs(W[0]).sum()], dW])
    unit_net = (W * R).sum(axis=1) - fee_rate * dW - (W * F).sum(axis=1)
    vol_hat = (pd.Series(unit_net).rolling(int(vol_window), min_periods=int(vol_min_periods))
               .std(ddof=1).shift(1) * np.sqrt(365.0)).to_numpy()

    T, N = W.shape
    W_out = np.zeros_like(W)
    w_prev = np.zeros(N)
    eq, peak = 1.0, 1.0
    k_hist = np.zeros(T)
    for t in range(T):
        if t < int(start_idx):
            continue
        v = vol_hat[t]
        if np.isfinite(v) and v > 0.0:
            k = min(float(k_max), float(target_vol) / max(float(v), float(vol_floor)))
        else:
            k = float(k_max)
        if dd_soft is not None and dd_hard is not None and dd_hard > dd_soft:
            dd = 1.0 - eq / peak
            k_dd = np.clip((float(dd_hard) - dd) / (float(dd_hard) - float(dd_soft)),
                           float(dd_floor), 1.0)
            k *= float(k_dd)
        cand = k * W[t]
        if max_weight is not None:
            cand = np.clip(cand, -float(max_weight), float(max_weight))
        if smooth_alpha is not None and t > int(start_idx):
            cand = (1.0 - float(smooth_alpha)) * w_prev + float(smooth_alpha) * cand
        W_out[t] = cand
        k_hist[t] = k
        turn = float(np.abs(cand - w_prev).sum())
        r = float(np.dot(cand, R[t])) - fee_rate * turn - float(np.dot(cand, F[t]))
        eq *= (1.0 + r)
        peak = max(peak, eq)
        w_prev = cand

    out = pd.DataFrame(W_out, index=dates, columns=cols)
    diag = {
        "mean_k": float(k_hist[int(start_idx):].mean()) if T > int(start_idx) else 0.0,
        "min_k": float(k_hist[int(start_idx):].min()) if T > int(start_idx) else 0.0,
        "max_k": float(k_hist[int(start_idx):].max()) if T > int(start_idx) else 0.0,
        "frac_flat": float((W_out[int(start_idx):].__abs__().sum(axis=1) < 1e-9).mean())
        if T > int(start_idx) else 0.0,
        "gross_mean": float(np.abs(W_out[int(start_idx):]).sum(axis=1).mean())
        if T > int(start_idx) else 0.0,
    }
    return out, diag
