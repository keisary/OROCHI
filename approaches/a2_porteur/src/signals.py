"""Signaux et poids de l'approche A2 « Le Porteur » (fonctions pures).

Convention causale : le poids ``w_t`` est fixe a la cloture de t et s'applique au
rendement t -> t+1 (moteur ``socle.backtest.engine``). Le signal de funding est
decale d'au moins un jour (``lag >= 1`` par defaut) : a la date t il n'utilise que
le funding des jours <= t-1, jamais le funding de t (qui est aussi facture a w_t
par le moteur : le decaler evite un artefact de backtest).

Idee economique : les perps au funding tres positif sont sur-achetes (les longs
paient les shorts) -> on les vend ; ceux au funding negatif -> on les achete.
Poids dollar-neutres (somme = 0) et gross = somme |w| = 1 chaque jour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def momentum(closes: pd.DataFrame, lookback: int = 30) -> pd.DataFrame:
    """Momentum simple sur ``lookback`` jours : close[t] / close[t-lookback] - 1."""
    return closes.astype(float) / closes.astype(float).shift(int(lookback)) - 1.0


def realized_vol(closes: pd.DataFrame, window: int = 30, min_periods: int = 30) -> pd.DataFrame:
    """Volatilite realisee : ecart-type des rendements quotidiens sur ``window`` jours."""
    rets = closes.astype(float).pct_change()
    return rets.rolling(int(window), min_periods=int(min_periods)).std()


def smoothed_funding(funding: pd.DataFrame, window: int = 7, lag: int = 1) -> pd.DataFrame:
    """Moyenne glissante du funding, strictement causale.

    A la date t : moyenne de funding[t-lag-window+1 .. t-lag]. ``lag=1`` => funding <= t-1.
    """
    f = funding.astype(float)
    if int(lag) > 0:
        f = f.shift(int(lag))
    return f.rolling(int(window), min_periods=int(window)).mean()


def cs_zscore(x: pd.DataFrame) -> pd.DataFrame:
    """Z-score cross-sectionnel par date (NaN ignores ; ecart-type ddof=0 comme S0)."""
    x = x.astype(float)
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0).replace(0.0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def cs_demean(x: pd.DataFrame) -> pd.DataFrame:
    """Retranche la moyenne cross-sectionnelle des valeurs actives (NaN ignores)."""
    return x.astype(float).sub(x.mean(axis=1), axis=0)


def residualize_cs(y: pd.DataFrame, x: pd.DataFrame, min_obs: int = 3) -> pd.DataFrame:
    """Residu de la regression cross-sectionnelle y ~ a + b*x, date par date.

    Pour chaque date, regression MCO sur les paires (y, x) finies ; le residu n'est
    defini que sur ces paires. Aucune information future n'est utilisee.
    """
    yv = y.astype(float).to_numpy()
    xv = x.reindex_like(y).astype(float).to_numpy()
    out = np.full_like(yv, np.nan, dtype=float)
    for i in range(yv.shape[0]):
        m = np.isfinite(yv[i]) & np.isfinite(xv[i])
        if int(m.sum()) < int(min_obs):
            continue
        xi = xv[i, m]
        yi = yv[i, m]
        X = np.column_stack([np.ones_like(xi), xi])
        beta, *_ = np.linalg.lstsq(X, yi, rcond=None)
        out[i, m] = yi - X @ beta
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def build_signal(funding: pd.DataFrame, closes: pd.DataFrame, elig: pd.DataFrame, *,
                 window: int = 7, lag: int = 1, residualize: bool = False,
                 mom_lookback: int = 30, exclude_abs: float | None = None) -> pd.DataFrame:
    """Signal cross-sectionnel z (date x symbole), NaN hors univers eligible.

    - funding lisse sur ``window`` jours avec ``lag`` jours de decalage ;
    - ``exclude_abs`` (ex. 0.003 = 0.3 %/j) : winsorise le funding a +/-seuil avant
      lissage ET exclut les noms dont le funding courant (t-lag) depasse le seuil
      (squeeze) ;
    - ``residualize`` : regression cross-sectionnelle du funding lisse sur le momentum
      ``mom_lookback`` jours, puis standardisation cross-sectionnelle du residu.
    """
    f = funding.astype(float)
    if int(lag) > 0:
        f = f.shift(int(lag))
    extreme = None
    if exclude_abs is not None:
        cap = float(exclude_abs)
        extreme = f.abs() > cap
        f = f.clip(lower=-cap, upper=cap)
    smooth = f.rolling(int(window), min_periods=int(window)).mean()
    elig_b = elig.reindex_like(smooth).fillna(False).astype(bool)
    active = elig_b & smooth.notna()
    if extreme is not None:
        active = active & ~extreme
    sig = smooth.where(active)
    if residualize:
        mom = momentum(closes.reindex_like(sig), mom_lookback).reindex_like(sig)
        valid = sig.notna() & mom.notna() & active
        sig = sig.where(valid)
        res = residualize_cs(sig, mom)
        return cs_zscore(res.where(valid))
    return cs_zscore(sig)


def weights_from_z(z: pd.DataFrame, *, scheme: str = "z", vol: pd.DataFrame | None = None,
                   quantile: float = 0.2, threshold: float | None = None) -> pd.DataFrame:
    """Poids dollar-neutres (somme 0) et gross 1 (somme |w| = 1) a partir du z.

    - ``threshold`` : les |z| <= seuil sont mis a 0 avant construction ;
    - ``scheme="z"`` : w proportionnel a -z (les z faibles = funding bas -> long) ;
    - ``scheme="z_vol"`` : w proportionnel a -z / vol_30 (vol plancher 1 %/j) ;
    - ``scheme="quantile"`` : long la fraction ``quantile`` la plus basse en z,
      short la fraction la plus haute, equiponderation dans chaque jambe (0.5/k).
    """
    z = z.astype(float)
    if threshold is not None:
        z = z.where(z.abs() > float(threshold))
    active = z.notna()

    if scheme == "quantile":
        w = pd.DataFrame(0.0, index=z.index, columns=z.columns)
        for dt in z.index:
            row = z.loc[dt].dropna()
            n = int(len(row))
            if n < 4:
                continue
            k = min(max(1, int(np.floor(n * float(quantile)))), n // 2)
            order = row.sort_values(kind="mergesort")
            longs = order.index[:k]
            shorts = order.index[-k:]
            w.loc[dt, longs] = 0.5 / k
            w.loc[dt, shorts] = -0.5 / k
        return w

    raw = -z
    if scheme == "z_vol":
        if vol is None:
            raise ValueError("scheme='z_vol' requiert vol")
        v = vol.reindex_like(z).clip(lower=0.01)
        raw = raw / v
    elif scheme != "z":
        raise ValueError(f"scheme inconnu: {scheme!r}")
    raw = raw.where(active)
    raw = cs_demean(raw).where(active)
    gross = raw.abs().sum(axis=1).replace(0.0, np.nan)
    return raw.div(gross, axis=0).fillna(0.0)


def apply_rebalance(weights: pd.DataFrame, freq: int = 1) -> pd.DataFrame:
    """Ne recalcule les poids que toutes les ``freq`` lignes (calendrier fixe, causal).

    Les lignes intermediaires conservent les poids de la derniere date de rebalance
    (aucun turnover entre deux rebalances). La ligne 0 est une date de rebalance.
    """
    w = weights.astype(float)
    freq = int(freq)
    if freq <= 1:
        return w.fillna(0.0)
    rows = np.arange(len(w))
    keep = (rows % freq) == 0
    out = w.copy()
    out.loc[~keep] = np.nan
    return out.ffill().fillna(0.0)


def strategy_weights(funding: pd.DataFrame, closes: pd.DataFrame, elig: pd.DataFrame, *,
                     window: int = 7, lag: int = 1, residualize: bool = False,
                     mom_lookback: int = 30, exclude_abs: float | None = None,
                     threshold: float | None = None, scheme: str = "z",
                     quantile: float = 0.2, rebal: int = 1, vol_window: int = 30) -> pd.DataFrame:
    """Pipeline complet signal -> poids, pour une variante A2."""
    z = build_signal(funding, closes, elig, window=window, lag=lag,
                     residualize=residualize, mom_lookback=mom_lookback,
                     exclude_abs=exclude_abs)
    vol = realized_vol(closes, vol_window) if scheme == "z_vol" else None
    w = weights_from_z(z, scheme=scheme, vol=vol, quantile=quantile, threshold=threshold)
    return apply_rebalance(w, rebal)
