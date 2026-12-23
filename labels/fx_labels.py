"""Labels FX (M3) — L1 (rendement normalisé), L1 cross-section, L3 (triple-barrière), L5 (log-vol future).

Pour chaque TF et chaque horizon h (barres) :
  L1  : r_{t,h} / (σ_t √h)          avec r_{t,h} = close_{t+h}/close_t − 1, σ_t = std(ret_1) sur W barres
  L1cs: L1 − moyenne cross-section (par date)
  L3  : +1 si la barrière haute (+k σ_t √h) est touchée la 1re, −1 si la basse, 0 sinon (timeout ou ambigu)
  L5  : log( sqrt( mean_{j=1..h} ret1_{t+j}² ) )   (vol réalisée forward)

Les séries sont traitées PAR INSTRUMENT sur sa propre séquence de barres (gère les trous des métaux).
Purge : voir purge_last_train_pos(test_start_pos, h) -> dernière position train autorisée.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_H: dict[str, tuple[int, ...]] = {"1h": (1, 4, 8, 24), "4h": (1, 2, 6, 12)}
SIGMA_W: dict[str, int] = {"1h": 96, "4h": 24}
K_BARRIER = 1.5


def _labels_symbol(g: pd.DataFrame, sigma_w: int, hs: tuple[int, ...]) -> pd.DataFrame:
    g = g.sort_values("ts").reset_index(drop=True)
    c = g["close"].to_numpy(dtype=float)
    hh = g["high"].to_numpy(dtype=float)
    ll = g["low"].to_numpy(dtype=float)
    n = len(c)
    ret1 = np.full(n, np.nan)
    ret1[1:] = c[1:] / c[:-1] - 1.0
    sigma = pd.Series(ret1).rolling(sigma_w, min_periods=sigma_w).std(ddof=1).to_numpy()

    out: dict[str, object] = {"ts": g["ts"].to_numpy(), "symbol": g["symbol"].iloc[0]}
    for h in hs:
        fwd = np.full(n, np.nan)
        fwd[: n - h] = c[h:] / c[: n - h] - 1.0
        sq = sigma * np.sqrt(h)
        out[f"l1_{h}"] = fwd / sq

        # --- L3 triple-barrière
        upper = c * (1.0 + K_BARRIER * sq)
        lower = c * (1.0 - K_BARRIER * sq)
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

        # --- L5 log-vol future
        acc = np.zeros(n)
        for j in range(1, h + 1):
            sh = np.full(n, np.nan)
            sh[: n - j] = ret1[j:]
            acc += sh ** 2
        fv = np.sqrt(acc / h)
        with np.errstate(divide="ignore", invalid="ignore"):
            l5 = np.log(np.where(fv > 0, fv, np.nan))
        out[f"l5_{h}"] = l5
    return pd.DataFrame(out)


def build_labels(panel: pd.DataFrame, tf: str, hs: tuple[int, ...] | None = None,
                 sigma_w: int | None = None) -> pd.DataFrame:
    """Construit les labels d'un TF. panel : ts, symbol, close, high, low."""
    hs = tuple(hs) if hs is not None else LABEL_H[tf]
    w = int(sigma_w) if sigma_w is not None else SIGMA_W[tf]
    parts = [_labels_symbol(g, w, hs) for _, g in panel.groupby("symbol", sort=True)]
    df = pd.concat(parts, ignore_index=True)

    # variante cross-section de L1 : retrait de la moyenne cross-section par date
    mi = pd.MultiIndex.from_frame(df[["ts", "symbol"]])
    for h in hs:
        wdf = df.pivot(index="ts", columns="symbol", values=f"l1_{h}")
        cs = wdf.sub(wdf.mean(axis=1), axis=0).stack().reindex(mi).to_numpy()
        df[f"l1cs_{h}"] = cs

    df = df.sort_values(["ts", "symbol"]).reset_index(drop=True)
    return df


def purge_last_train_pos(test_start_pos: int, h: int) -> int:
    """Dernière position (index de barre) de train autorisée : le label (h barres) + marge 1 barre
    ne doit pas toucher la première position du test."""
    return test_start_pos - h - 2


def purge_train_mask(train_positions: np.ndarray, test_start_pos: int, h: int) -> np.ndarray:
    """Masque booléen sur des positions de train (1 si la ligne est conservée après purge)."""
    return np.asarray(train_positions) <= purge_last_train_pos(test_start_pos, h)
