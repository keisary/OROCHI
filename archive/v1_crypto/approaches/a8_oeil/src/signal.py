"""A8 « L'Œil » — signaux cross-sectionnels a partir des features order-flow intraday."""
from __future__ import annotations

import numpy as np
import pandas as pd


def xs_z(frame: pd.DataFrame, clip: float = 3.0, min_names: int = 8) -> pd.DataFrame:
    """z-score cross-sectionnel par date (moyenne/ecart-type cross-section, winsorise)."""
    x = frame.astype(float)
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0).replace(0.0, np.nan)
    z = x.sub(mu, axis=0).div(sd, axis=0)
    z = z.clip(lower=-clip, upper=clip)
    n = x.notna().sum(axis=1)
    return z.where(n >= min_names)


def composite(frames: dict[str, pd.DataFrame], spec: dict[str, float],
              clip: float = 3.0, min_names: int = 8) -> pd.DataFrame:
    """Score = moyenne ponderee de z-scores cross-sectionnels de features.

    ``spec`` : {nom_feature: poids}. Les poids negatifs inversent le signe.
    Le score est normalise par la somme des |poids| des features disponibles ce jour-la
    (NaN ignorees) pour rester comparable entre dates.
    """
    num = None
    den = None
    for name, w in spec.items():
        if name not in frames:
            raise KeyError(f"feature inconnue: {name}")
        z = xs_z(frames[name], clip=clip, min_names=min_names) * float(w)
        ok = z.notna().astype(float)
        zz = z.fillna(0.0)
        num = zz if num is None else num.add(zz, fill_value=0.0)
        den = ok if den is None else den.add(ok, fill_value=0.0)
    assert num is not None and den is not None
    return num.div(den.replace(0.0, np.nan))


def quantile_weights(score: pd.DataFrame, frac: float = 0.2, min_names: int = 10,
                     max_side: int = 8) -> pd.DataFrame:
    """Poids long top-frac / short bottom-frac, equiponderes, |w| = 1, net = 0.

    Pour chaque date : n_side = clamp(floor(frac * n_valid), 1, max_side).
    Les egalites sont departagees par ordre alphabetique des colonnes (deterministe).
    """
    cols = list(score.columns)
    w = pd.DataFrame(0.0, index=score.index, columns=cols)
    s = score.to_numpy(dtype=float)
    idx = np.arange(len(cols))
    for i in range(s.shape[0]):
        row = s[i]
        valid = np.isfinite(row)
        n = int(valid.sum())
        if n < int(min_names):
            continue
        k = int(np.floor(frac * n))
        k = max(1, min(k, int(max_side)))
        order = np.lexsort((idx[valid], -row[valid]))  # tri stable : score desc, puis symbole
        names = np.flatnonzero(valid)[order]
        long_idx = names[:k]
        short_idx = names[-k:]
        w.iloc[i, long_idx] = 0.5 / k
        w.iloc[i, short_idx] = -0.5 / k
    return w


def smooth_weights(w: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Lisse les poids cibles par moyenne glissante causale (fenetre finissant a t).

    Equivaut a detenir chaque jour la moyenne des portefeuilles cibles des ``window``
    derniers jours (overlapping portfolios) : reduit fortement le turnover, aucune
    information > t n'est utilisee. Renormalise |w| = 1 par date.
    """
    window = int(window)
    if window <= 1:
        return w.copy()
    s = w.fillna(0.0).rolling(window, min_periods=1).mean()
    den = s.abs().sum(axis=1).replace(0.0, np.nan)
    return s.div(den, axis=0).fillna(0.0)


def apply_eligibility(w: pd.DataFrame, elig: pd.DataFrame) -> pd.DataFrame:
    """Met a zero les poids hors univers eligible puis renormalise |w| = 1 par date."""
    ww = w.reindex(index=elig.index, columns=elig.columns).fillna(0.0).astype(float)
    ww = ww.where(elig.reindex_like(ww).fillna(False), 0.0)
    den = ww.abs().sum(axis=1).replace(0.0, np.nan)
    return ww.div(den, axis=0).fillna(0.0)
