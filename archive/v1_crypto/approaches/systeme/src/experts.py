"""Experts du système composite : momentum, carry, reversal, méta-filtre (A4).

Tous les poids sont causaux, dollar-neutres (somme ≈ 0), gross = Σ|w| ≈ 1 sur l'univers
éligible. Les fonctions sont pures et testables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cs_demean(x: pd.DataFrame) -> pd.DataFrame:
    return x.astype(float).sub(x.mean(axis=1), axis=0)


def cs_zscore(x: pd.DataFrame) -> pd.DataFrame:
    x = x.astype(float)
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0).replace(0.0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def renorm(w: pd.DataFrame) -> pd.DataFrame:
    """Renormalise gross |w| = 1 chaque jour (0 si aucune position)."""
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(den, axis=0).fillna(0.0)


def _mask_elig(raw: pd.DataFrame, elig: pd.DataFrame) -> pd.DataFrame:
    e = elig.reindex(index=raw.index, columns=raw.columns).fillna(False).astype(bool)
    return raw.where(e, 0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def momentum_weights(closes: pd.DataFrame, elig: pd.DataFrame, lookback: int = 30,
                     vol_scaled: bool = False, vol_window: int = 30,
                     min_vol: float = 0.005) -> pd.DataFrame:
    """Expert momentum : signe du rendement ``lookback`` j, ± inverse-vol optionnel.

    - vol_scaled=False : poids = signe, renormalisé |w|=1 (≡ tsmom_30 de S0) ;
    - vol_scaled=True  : poids = signe / max(vol_30, min_vol), puis |w|=1.
    """
    c = closes.astype(float)
    mom = c / c.shift(int(lookback)) - 1.0
    side = np.sign(mom).where(mom.notna(), 0.0)
    raw = side
    if vol_scaled:
        vol = c.pct_change().rolling(int(vol_window), min_periods=int(vol_window)).std(ddof=1)
        raw = side / vol.clip(lower=float(min_vol))
    raw = _mask_elig(raw, elig)
    return renorm(raw)


def reversal_weights(closes: pd.DataFrame, elig: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Expert reversal : −signe du rendement ``lookback`` j (retournement court terme)."""
    c = closes.astype(float)
    ret = c / c.shift(int(lookback)) - 1.0
    raw = (-np.sign(ret)).where(ret.notna(), 0.0)
    raw = _mask_elig(raw, elig)
    return renorm(raw)


def carry_weights(funding: pd.DataFrame, elig: pd.DataFrame, window: int = 7, lag: int = 1,
                  quantile: float = 0.2, scheme: str = "quantile") -> pd.DataFrame:
    """Expert carry (funding) : long funding bas / short funding haut.

    Réplique A2 : funding lissé sur ``window`` jours et décalé de ``lag`` jours (lag ≥ 1 :
    poids de t n'utilise que funding ≤ t−1), z-score cross-sectionnel, puis
    - scheme='quantile' : quintiles 20 % équipondérés (A2-E08) ;
    - scheme='z' : poids ∝ −z démeané, |w|=1.
    """
    f = funding.astype(float).shift(int(lag))
    smooth = f.rolling(int(window), min_periods=int(window)).mean()
    e = elig.reindex(index=smooth.index, columns=smooth.columns).fillna(False).astype(bool)
    sig = smooth.where(e & smooth.notna())
    z = cs_zscore(sig)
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
    if scheme == "z":
        raw = (-z).where(z.notna(), 0.0)
        raw = cs_demean(raw.where(z.notna()))
        return renorm(raw.fillna(0.0))
    raise ValueError(f"scheme inconnu: {scheme!r}")


def meta_weights(data: dict, threshold: float = 0.55, seed: int = 42, horizon: int = 14,
                 k_barrier: float = 1.5, lookback_signal: int = 30,
                 cache_path: str | None = None) -> pd.DataFrame:
    """Expert méta-filtre : A4 (LightGBM p(win) triple-barrière sur signaux tsmom_30).

    Réutilise les briques A4 (features causales, labels triple-barrière, walk-forward purgé
    train 365 / test 90 / embargo 7 avec purge des labels t+H ≥ test_start). Seuil 0.55 :
    poids brut = side × (p − 0.55), |w|=1 chaque jour. Les probas ne sont calculées que
    sur les fenêtres test (0 ailleurs).
    """
    if cache_path is not None:
        import os
        if os.path.exists(cache_path):
            return pd.read_pickle(cache_path)

    from socle.backtest.walkforward import purged_splits
    from approaches.a4_filtre.src.features import signal_frame
    from approaches.a4_filtre.src.labels import barrier_sigma, labels_frame
    from approaches.a4_filtre.src.meta import (
        MODEL_PARAMS, select_and_size, walk_forward_predict, weights_from_selection,
    )

    closes, highs, lows = data["close"], data["high"], data["low"]
    qv, tbq = data["quote_volume"], data["taker_buy_quote"]
    funding_w = data["funding"]
    elig = data["elig"]
    dates = data["dates"]

    sig = signal_frame(closes, qv, tbq, funding_w, elig, lookback_signal=lookback_signal)
    sig["date_idx"] = sig["date_idx"].astype(int)
    side_wide = pd.DataFrame(
        np.sign((closes / closes.shift(lookback_signal) - 1.0).to_numpy()),
        index=closes.index, columns=closes.columns,
    ).fillna(0.0)
    sigma = barrier_sigma(closes.pct_change(), window=20, horizon=horizon)
    lab_wide = labels_frame(closes, highs, lows, side_wide, sigma, horizon=horizon, k=k_barrier)
    mi = pd.MultiIndex.from_arrays([sig["ts"], sig["symbol"]])
    sig["label"] = lab_wide.stack().reindex(mi).to_numpy()

    splits = list(purged_splits(len(dates), 365, 90, 7))
    params = dict(MODEL_PARAMS)
    params["random_state"] = int(seed)
    prob = walk_forward_predict(sig, splits, horizon=horizon, params=params)
    sel = select_and_size(sig, prob, threshold)
    w = weights_from_selection(sel, dates, closes.columns)
    if cache_path is not None:
        import os
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        w.to_pickle(cache_path)
    return w


def expert_returns(weights: pd.DataFrame, closes: pd.DataFrame, funding: pd.DataFrame | None,
                   cost) -> pd.Series:
    """Rendements nets journaliers d'un jeu de poids (même convention que le moteur).

    net_t = gross_t − frais(turnover_t) − funding_t, avec gross_t = Σ w_t·(close_{t+1}/close_t−1).
    """
    from socle.backtest.costs import CostModel  # noqa: F401  (type hint)

    w = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w * rets).sum(axis=1)
    dW = w.diff()
    if len(dW):
        dW.iloc[0] = w.iloc[0]
    turn = dW.abs().sum(axis=1)
    fees = cost.trade_cost(turn)
    if funding is not None:
        f = funding.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
        fc = (w * f).sum(axis=1)
    else:
        fc = pd.Series(0.0, index=closes.index)
    return (gross - fees - fc).fillna(0.0)
