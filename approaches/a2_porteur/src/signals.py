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
                 mom_lookback: int = 30, exclude_abs: float | None = None,
                 min_age: int = 0, squeeze_cap: float | None = None,
                 squeeze_lookback: int = 7, agg: str = "mean") -> pd.DataFrame:
    """Signal cross-sectionnel z (date x symbole), NaN hors univers eligible.

    - funding lisse sur ``window`` jours avec ``lag`` jours de decalage (``lag=0`` =
      funding du jour t, connu a la cloture de t : causal des lors que le funding
      facture est f_{t+1}) ;
    - ``exclude_abs`` (ex. 0.003 = 0.3 %/j) : winsorise le funding a +/-seuil avant
      lissage ET exclut les noms dont le funding courant (t-lag) depasse le seuil
      (squeeze) ;
    - ``min_age`` : exclut les listings plus jeunes que ``min_age`` jours de bourse
      (age = nombre de closes non-NaN jusqu'a t inclus) ;
    - ``squeeze_cap`` : exclut les noms dont le rendement passe sur
      ``squeeze_lookback`` jours depasse +/-``squeeze_cap`` (run-up / crash) ;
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
    win = int(window)
    if agg == "median":
        smooth = f.rolling(win, min_periods=win).median()
    elif agg == "mean":
        smooth = f.rolling(win, min_periods=win).mean()
    else:
        raise ValueError(f"agg inconnu: {agg!r}")
    elig_b = elig.reindex_like(smooth).fillna(False).astype(bool)
    active = elig_b & smooth.notna()
    if extreme is not None:
        active = active & ~extreme
    if int(min_age) > 0:
        active = active & (listing_age(closes.reindex_like(smooth)) >= int(min_age))
    if squeeze_cap is not None:
        lb = int(squeeze_lookback)
        run = closes.reindex_like(smooth).astype(float) / closes.reindex_like(smooth).astype(float).shift(lb) - 1.0
        active = active & ~(run.abs() > float(squeeze_cap)).fillna(True)
    sig = smooth.where(active)
    if residualize:
        mom = momentum(closes.reindex_like(sig), mom_lookback).reindex_like(sig)
        valid = sig.notna() & mom.notna() & active
        sig = sig.where(valid)
        res = residualize_cs(sig, mom)
        return cs_zscore(res.where(valid))
    return cs_zscore(sig)


def listing_age(closes: pd.DataFrame) -> pd.DataFrame:
    """Age en jours de bourse : nombre de closes non-NaN jusqu'a la date t inclus."""
    return closes.astype(float).notna().cumsum()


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


# ---------------------------------------------------------------------------
# Deep-dive v2 : construction de portefeuille et overlays de risque
# ---------------------------------------------------------------------------

def _cap_leg(vec: np.ndarray, total: float, cap: float) -> np.ndarray:
    """Borne chaque poids d'une jambe a ``cap`` puis renormalise la somme a ``total``.

    Water-filling exact : si ``len(vec) * cap < total`` la contrainte est infaisable
    et tous les poids sont mis au plafond (le gross est alors < ``total``).
    """
    raw = np.asarray(vec, dtype=float).copy()
    s = raw.sum()
    if s <= 0:
        return np.zeros_like(raw)
    raw = raw / s
    if len(raw) * float(cap) < float(total) - 1e-12:
        return np.full_like(raw, float(cap))
    free = np.ones(len(raw), dtype=bool)
    x = np.zeros_like(raw)
    while free.any():
        lam = (float(total) - x[~free].sum()) / raw[free].sum()
        cand = lam * raw
        over = free & (cand > float(cap) + 1e-15)
        if not over.any():
            x[free] = cand[free]
            break
        x[over] = float(cap)
        free[over] = False
    return x


def quantile_weights(z: pd.DataFrame, *, quantile: float = 0.2,
                     vol: pd.DataFrame | None = None, invvol: bool = False,
                     band: float = 0.0, cap: float | None = None,
                     vol_floor: float = 0.005) -> pd.DataFrame:
    """Poids dollar-neutres (somme 0, gross 1) long low-z / short high-z.

    - selection : fraction ``quantile`` la plus basse en z -> long (+0.5), la plus
      haute -> short (-0.5), equiponderee dans chaque jambe ;
    - ``invvol=True`` : au sein de chaque jambe, poids proportionnels a 1/vol
      (``vol`` = vol quotidienne, plancher ``vol_floor``) ; les noms sans vol sont
      ecartes de la jambe ;
    - ``band > 0`` : bande de no-trade (hysteresis). Un nom deja long reste long
      tant que son rang reste <= quantile+band ; un nom deja short reste short tant
      que son rang reste >= 1-quantile-band. Les nouvelles entrees restent aux
      seuils stricts quantile / 1-quantile ;
    - ``cap`` : plafond |w_i| par nom (applique par jambe puis renormalise).
    """
    zf = z.astype(float)
    cols = zf.columns
    out = pd.DataFrame(0.0, index=zf.index, columns=cols)
    prev: pd.Series | None = None
    q = float(quantile)
    b = float(band)
    if q <= 0 or q >= 0.5:
        raise ValueError(f"quantile doit etre dans (0, 0.5), recu {quantile!r}")
    if b < 0 or b >= 0.5 - q:
        raise ValueError(f"band doit etre dans [0, 0.5-quantile), recu {band!r}")
    # chemin rapide (sans hysteresis ni invvol/cap) : boucle numpy sur les lignes
    if b <= 0 and not invvol and cap is None:
        arr = zf.to_numpy(dtype=float)
        out_arr = np.zeros_like(arr)
        for i in range(arr.shape[0]):
            row = arr[i]
            finite = np.flatnonzero(np.isfinite(row))
            n = int(finite.size)
            if n < 4:
                continue
            k = min(max(1, int(np.floor(n * q))), n // 2)
            order = np.argsort(row[finite], kind="stable")
            out_arr[i, finite[order[:k]]] = 0.5 / k
            out_arr[i, finite[order[-k:]]] = -0.5 / k
        return pd.DataFrame(out_arr, index=zf.index, columns=cols)
    for dt in zf.index:
        row = zf.loc[dt].dropna()
        n = int(len(row))
        if n < 4:
            prev = None
            continue
        k = min(max(1, int(np.floor(n * q))), n // 2)
        order = row.sort_values(kind="mergesort")
        long_names = list(order.index[:k])
        short_names = list(order.index[-k:])
        if b > 0 and prev is not None:
            kb = min(n // 2, max(k, int(np.floor(n * (q + b)))))
            hold_long = list(order.index[:kb])
            hold_short = list(order.index[-kb:])
            pr = prev.reindex(row.index).fillna(0.0)
            was_long = set(pr.index[pr.to_numpy() > 0])
            was_short = set(pr.index[pr.to_numpy() < 0])
            strict_long = set(long_names)
            strict_short = set(short_names)
            long_set = strict_long | (was_long & set(hold_long))
            short_set = strict_short | (was_short & set(hold_short))
            # un nom promu strictement short ne reste pas long (et inversement)
            long_set -= strict_short
            short_set -= strict_long
            long_names = [nm for nm in order.index if nm in long_set]
            short_names = [nm for nm in order.index[::-1] if nm in short_set]

        def _leg(names, side_positive: bool) -> pd.Series:
            wv = pd.Series(0.0, index=cols)
            if len(names) == 0:
                return wv
            if invvol:
                if vol is None:
                    raise ValueError("invvol=True requiert vol")
                names = pd.Index(list(names))
                vv = vol.loc[dt].reindex(names).astype(float)
                ok = np.isfinite(vv.to_numpy()) & (vv.to_numpy() > 0)
                names = names[ok]
                vv = vv[ok]
                if len(names) == 0:
                    return wv
                raw = 1.0 / vv.clip(lower=float(vol_floor)).to_numpy()
            else:
                raw = np.ones(len(names), dtype=float)
            raw = raw / raw.sum()
            if cap is not None:
                raw = _cap_leg(raw, 1.0, float(cap) * 2.0)  # cap sur |w| apres passage a 0.5
            vals = (0.5 * raw) if side_positive else (-0.5 * raw)
            wv.loc[names] = vals
            return wv

        w_long = _leg(long_names, True)
        w_short = _leg(short_names, False)
        if w_long.abs().sum() <= 0 or w_short.abs().sum() <= 0:
            prev = None
            continue
        row_w = w_long + w_short
        out.loc[dt] = row_w.to_numpy()
        prev = row_w
    return out


def net_returns(weights: pd.DataFrame, closes: pd.DataFrame,
                funding_billed: pd.DataFrame | None = None, cost=None) -> pd.Series:
    """Rendements nets panel (prix - frais - funding), convention du moteur OROCHI."""
    from socle.backtest.costs import CostModel
    cost = cost or CostModel(taker_bps=5.0, slippage_bps=1.0)
    closes = closes.sort_index()
    w = weights.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w * rets).sum(axis=1)
    dW = w.diff()
    if len(dW):
        dW.iloc[0] = w.iloc[0]
    fees = cost.trade_cost(dW.abs().sum(axis=1))
    if funding_billed is not None:
        f = funding_billed.reindex(index=closes.index, columns=closes.columns).fillna(0.0).astype(float)
        fund = (w * f).sum(axis=1)
    else:
        fund = pd.Series(0.0, index=closes.index)
    return (gross - fees - fund).fillna(0.0)


def apply_vol_target(weights: pd.DataFrame, closes: pd.DataFrame, *,
                     funding_billed: pd.DataFrame | None = None,
                     target_vol: float = 0.20, vol_window: int = 30,
                     max_leverage: float = 2.0, min_scale: float = 0.0,
                     cost=None) -> pd.DataFrame:
    """Vol targeting causal : mise a l'echelle du book par target_vol / vol realisee.

    La vol realisee est celle des rendements nets *de base* sur ``vol_window`` jours,
    decalee d'un jour (``shift(1)``) : la mise a l'echelle de t n'utilise que des
    rendements realises jusqu'a t-1 (donc connus a la cloture de t). Le facteur est
    borne a ``[min_scale, max_leverage]`` ; les premieres lignes (vol NaN) restent
    a l'echelle 1.
    """
    base = net_returns(weights, closes, funding_billed=funding_billed, cost=cost)
    rv = base.rolling(int(vol_window), min_periods=int(vol_window)).std().shift(1) * np.sqrt(365.0)
    scale = (float(target_vol) / rv).replace([np.inf, -np.inf], np.nan)
    scale = scale.clip(lower=float(min_scale), upper=float(max_leverage)).fillna(1.0)
    return weights.mul(scale, axis=0)


def strategy_weights_v2(funding: pd.DataFrame, closes: pd.DataFrame, elig: pd.DataFrame, *,
                        window: int = 7, lag: int = 1, residualize: bool = False,
                        mom_lookback: int = 30, exclude_abs: float | None = None,
                        threshold: float | None = None, scheme: str = "quantile",
                        quantile: float = 0.2, rebal: int = 1, vol_window: int = 30,
                        min_age: int = 0, squeeze_cap: float | None = None,
                        squeeze_lookback: int = 7, agg: str = "mean",
                        invvol: bool = False, band: float = 0.0, cap: float | None = None,
                        vol_target: float | None = None, vt_window: int = 30,
                        vt_max_leverage: float = 2.0,
                        funding_billed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pipeline complet v2 : signal -> poids -> rebalance -> vol targeting.

    Avec les valeurs par defaut (lag=1, min_age=0, squeeze_cap=None, band=0,
    invvol=False, cap=None, vol_target=None), retrouve exactement la v0.
    """
    z = build_signal(funding, closes, elig, window=window, lag=lag,
                     residualize=residualize, mom_lookback=mom_lookback,
                     exclude_abs=exclude_abs, min_age=min_age,
                     squeeze_cap=squeeze_cap, squeeze_lookback=squeeze_lookback, agg=agg)
    vol = realized_vol(closes, vol_window) if (scheme == "z_vol" or invvol) else None
    if scheme == "quantile":
        if float(band) <= 0.0 and not invvol and cap is None:
            w = weights_from_z(z, scheme="quantile", quantile=quantile, threshold=threshold)
        else:
            if threshold is not None:
                z = z.where(z.abs() > float(threshold))
            w = quantile_weights(z, quantile=quantile, vol=vol, invvol=invvol, band=band, cap=cap)
    else:
        w = weights_from_z(z, scheme=scheme, vol=vol, quantile=quantile, threshold=threshold)
    w = apply_rebalance(w, rebal)
    if vol_target is not None:
        w = apply_vol_target(w, closes, funding_billed=funding_billed, target_vol=float(vol_target),
                             vol_window=vt_window, max_leverage=vt_max_leverage)
    return w
