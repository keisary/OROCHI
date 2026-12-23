"""Labels triple-barrière (horizon H, barrières ±k·σ, chemin high/low futur)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier_labels(
    close: pd.DataFrame | np.ndarray,
    high: pd.DataFrame | np.ndarray,
    low: pd.DataFrame | np.ndarray,
    side: pd.DataFrame | np.ndarray,
    sigma: pd.DataFrame | np.ndarray,
    horizon: int = 14,
    k: float = 1.5,
) -> pd.DataFrame | np.ndarray:
    """Labels binaires triple-barrière, alignés sur (t, symbole).

    Entrée : matrices (T x S), index temps. ``side`` ∈ {-1, 0, +1} est le côté du
    signal primaire pris a la cloture de t ; ``sigma`` = vol réalisée 20j × sqrt(H)
    (écart-type de prix attendu sur l'horizon).

    Pour un signal à t (entrée = close[t]), on parcourt les barres t+1 .. t+H :
      - long  : succès si high >= close[t]·(1 + k·σ) ; échec si low <= close[t]·(1 - k·σ)
      - short : succès si low  <= close[t]·(1 - k·σ) ; échec si high >= close[t]·(1 + k·σ)
    Le label vaut 1 si la barrière de succès est touchée en premier, 0 sinon
    (échec ou barrière de temps). Si les deux barrières sont touchées dans la
    MÊME barre, on retient l'échec (0), convention conservatrice.
    NaN si side == 0, sigma invalide (<=0/NaN), ou fenêtre future incomplète
    (t + H >= T).
    """
    c = np.asarray(close, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    s = np.asarray(side, dtype=float)
    sg = np.asarray(sigma, dtype=float)
    if not (c.shape == h.shape == l.shape == s.shape == sg.shape):
        raise ValueError("close/high/low/side/sigma doivent avoir la même forme (T,S)")
    if c.ndim != 2:
        raise ValueError("matrices 2D attendues")
    T, S = c.shape
    out = np.full((T, S), np.nan, dtype=float)

    upper_mult = 1.0 + float(k) * sg
    lower_mult = 1.0 - float(k) * sg
    valid_entry = np.isfinite(sg) & (sg > 0.0) & (s != 0.0) & np.isfinite(c) & (c > 0.0)
    # si k*sigma >= 1, la barrière basse est <= 0 : on borne pour rester sensé
    lower_mult = np.maximum(lower_mult, 0.0)
    upper = c * upper_mult
    lower = c * lower_mult

    long_ = s > 0.0
    short_ = s < 0.0

    # première barrière touchée
    first = np.zeros((T, S), dtype=float)  # 0 = temps/échec, 1 = succès
    resolved = np.zeros((T, S), dtype=bool)
    # fenêtre complète requise
    full = np.zeros((T, S), dtype=bool)
    if horizon <= T:
        full[: T - horizon, :] = True
        # symbole avec trous : on exige les barres futures non NaN (high/low/close)
        pass

    for step in range(1, int(horizon) + 1):
        tgt = slice(0, T - step)
        t_fut = slice(step, T)
        hi = h[t_fut]
        lo = l[t_fut]
        up = upper[tgt]
        dn = lower[tgt]
        lo_side = long_[tgt]
        sh_side = short_[tgt]
        succ = np.where(lo_side, hi >= up, np.where(sh_side, lo <= dn, False))
        fail = np.where(lo_side, lo <= dn, np.where(sh_side, hi >= up, False))
        # NaN dans le futur => pas de touche
        active = (~resolved[tgt]) & valid_entry[tgt] & np.isfinite(hi) & np.isfinite(lo)
        assign = active & (succ | fail)
        vals = succ & ~fail  # les deux touchés dans la même barre -> 0 (conservateur)
        first[tgt] = np.where(assign, vals.astype(float), first[tgt])
        resolved[tgt] = resolved[tgt] | assign

    ok = valid_entry & full
    out[ok] = first[ok]
    return out


def labels_frame(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame,
                 side: pd.DataFrame, sigma: pd.DataFrame,
                 horizon: int = 14, k: float = 1.5) -> pd.DataFrame:
    """Version DataFrame (mêmes index/colonnes que close)."""
    arr = triple_barrier_labels(close, high, low, side, sigma, horizon=horizon, k=k)
    return pd.DataFrame(arr, index=close.index, columns=close.columns)


def barrier_sigma(ret: pd.DataFrame, window: int = 20, horizon: int = 14) -> pd.DataFrame:
    """σ = vol réalisée 20j (std ddof=1) × sqrt(H), causale (<= t)."""
    vol = ret.rolling(int(window), min_periods=int(window)).std(ddof=1)
    return vol * np.sqrt(float(horizon))


def sign_labels(close: pd.DataFrame, side: pd.DataFrame, horizon: int = 14) -> pd.DataFrame:
    """Label « succès P&L » : 1 si side·(close[t+H]/close[t] − 1) > 0, 0 sinon.

    Variante de méta-labeling du ch.3 (bin = signe du rendement à la barrière
    verticale). NaN si side == 0, horizon incomplet (t + H >= T) ou prix manquant.
    """
    c = pd.DataFrame(close).astype(float)
    s = pd.DataFrame(side).reindex(index=c.index, columns=c.columns).astype(float)
    fwd = c.shift(-int(horizon)) / c - 1.0
    lab = np.where(np.sign(fwd) == s, 1.0, 0.0)
    lab = np.where(np.isfinite(fwd) & (s != 0.0) & np.isfinite(c) & (c > 0.0), lab, np.nan)
    return pd.DataFrame(lab, index=c.index, columns=c.columns)
