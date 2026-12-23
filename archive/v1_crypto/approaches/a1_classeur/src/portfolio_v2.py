"""Construction des poids v2 pour A1 « Le Classeur » (deep-dive).

Le signal est un score cross-sectionnel par (date, symbole). La construction des
poids est causale (boucle sequentielle sur les dates, aucune information > t) et
ajoute, dans l'ordre :

  1. cible brute dollar-neutre, |w|_1 = 1 : ``decile`` (v0), ``rank`` (lineaire en
     rang), ``rank2`` (rang au carre, plus concentre), ``zscore`` (z winsorise) ;
  2. plafond de concentration |w_i| <= cap (re-normalise, dollar-neutre) ;
  3. hedge beta BTC : w_BTC <- w_BTC - beta_p, puis |w|_1 = 1 (beta-neutre) ;
  4. controle du turnover : rebalance tous les R jours, ajustement partiel alpha,
     bande de no-trade (|delta w_i| < band -> pas de trade) ;
  5. vol targeting : k_t = clip(vol_target / sigma_hat_t, 0, k_max), sigma_hat =
     vol realisee trailee (lookback 20 j) du portefeuille cible non echelle
     (rendements passes uniquement), w_final = k_t * w_tenu.

Toutes les variantes sont des champs de ``PortSpec``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

VOL_DAYS = 365.0


@dataclass(frozen=True)
class PortSpec:
    mode: str = "rank"            # rank | rank2 | decile | zscore
    rebalance: int = 5
    alpha: float = 1.0
    band: float = 0.0
    cap: float | None = 0.05
    vol_target: float | None = None
    vol_lookback: int = 20
    vol_min_obs: int = 10
    k_max: float = 1.0
    beta_neutral: bool = False
    min_names: int = 4
    smooth: int = 1               # moyenne mobile trailee des scores (1 = aucune)
    fund_excl_short: float = 0.0  # exclut de la jambe short les noms dont le rang de
    fund_excl_all: float = 0.0    # fund_mean_7 est < q ; idem tout le portefeuille

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ----------------------------------------------------------------------------- cible
def _base_target(s: np.ndarray, m: np.ndarray, mode: str, min_names: int = 4) -> np.ndarray:
    """Cible dollar-neutre |w|_1 = 1 depuis une ligne de scores (NaN hors univers)."""
    ok = np.isfinite(s) & m
    n = int(ok.sum())
    w = np.zeros_like(s, dtype=float)
    if n < min_names:
        return w
    x = s[ok]
    idx = np.flatnonzero(ok)
    if mode == "decile":
        k = max(1, int(np.floor(0.1 * n)))
        order = np.argsort(x, kind="mergesort")
        w[idx[order[-k:]]] = 0.5 / k
        w[idx[order[:k]]] = -0.5 / k
        return w
    if mode in ("rank", "rank2"):
        r = pd.Series(x).rank(method="average").to_numpy() / (n + 1.0) - 0.5
        if mode == "rank2":
            r = np.sign(r) * np.abs(r) ** 2
        r = r - r.mean()
        den = np.abs(r).sum()
        w[idx] = r / den if den > 0 else 0.0
        return w
    if mode == "zscore":
        z = (x - x.mean()) / (x.std() + 1e-12)
        z = np.clip(z, -2.0, 2.0)
        z = z - z.mean()
        den = np.abs(z).sum()
        w[idx] = z / den if den > 0 else 0.0
        return w
    raise ValueError(f"mode de poids inconnu: {mode}")


def _cap_weights(w: np.ndarray, cap: float, ok: np.ndarray) -> np.ndarray:
    """Plafond |w_i| <= cap, par jambe (long +0.5 / short -0.5) -> $neutre, |w|_1 = 1.

    Allocation proportionnelle plafonnee (water-filling par dichotomie sur lambda :
    w_i = min(lambda * a_i, cap)). Si le plafond est infeasible (trop peu de noms),
    l'allocation est simplement renormalisee (le plafond ne peut pas tenir).
    """
    if cap is None:
        return w
    out = np.zeros_like(w, dtype=float)
    for positive in (True, False):
        m = (w > 0) if positive else (w < 0)
        a = np.abs(w[m])
        if a.size == 0:
            continue
        tgt = 0.5
        if a.max() <= cap + 1e-15:
            out[m] = np.sign(w[m]) * a * (tgt / a.sum())
            continue
        lo, hi = 0.0, tgt / max(float(a[a > 0].min()), 1e-12)
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            if float(np.minimum(mid * a, cap).sum()) < tgt:
                lo = mid
            else:
                hi = mid
        v = np.minimum(hi * a, cap)
        s = float(v.sum())
        if s > 0:
            v = v * (tgt / s)
        out[m] = np.sign(w[m]) * v
    return out


def _beta_hedge(w: np.ndarray, beta_row: np.ndarray, btc_idx: int | None) -> np.ndarray:
    """Hedge beta BTC : w_BTC <- w_BTC - beta_p du portefeuille, puis |w|_1 = 1."""
    if btc_idx is None:
        return w
    b = np.clip(np.where(np.isfinite(beta_row), beta_row, 1.0), 0.0, 3.0)
    beta_p = float(np.dot(w, b))
    w = w.copy()
    w[btc_idx] -= beta_p
    den = np.abs(w).sum()
    return w / den if den > 0 else w


# ----------------------------------------------------------------------------- pass 1
def _renorm_sides(w: np.ndarray) -> np.ndarray:
    """Renormalise chaque jambe a +/-0.5 (dollar-neutre, |w|_1 = 1)."""
    out = w.copy()
    pos = out > 0
    neg = out < 0
    if pos.any():
        s = out[pos].sum()
        if s > 0:
            out[pos] = out[pos] / s * 0.5
    if neg.any():
        s = -out[neg].sum()
        if s > 0:
            out[neg] = out[neg] / s * 0.5
    return out


def _apply_funding_filter(w: np.ndarray, fund_row: np.ndarray, spec: "PortSpec") -> np.ndarray:
    """Exclut les noms a funding trop negatif (cout de short) puis renormalise les jambes."""
    if spec.fund_excl_short <= 0 and spec.fund_excl_all <= 0:
        return w
    ok = np.isfinite(fund_row) & (w != 0)
    if ok.sum() < 4:
        return w
    fr = np.full_like(w, np.nan)
    fr[ok] = pd.Series(fund_row[ok]).rank(method="average").to_numpy() / (ok.sum() + 1.0)
    out = w.copy()
    if spec.fund_excl_all > 0:
        out[(fr < spec.fund_excl_all) & (w != 0)] = 0.0
    elif spec.fund_excl_short > 0:
        out[(fr < spec.fund_excl_short) & (w < 0)] = 0.0
    return _renorm_sides(out)


def held_weights(scores: pd.DataFrame, eligible: pd.DataFrame, spec: PortSpec,
                 beta: pd.DataFrame | None = None,
                 funding: pd.DataFrame | None = None) -> pd.DataFrame:
    """Poids tenus AVANT vol targeting (rebalance, bande, alpha, cap, hedge beta)."""
    idx, cols = scores.index, scores.columns
    if int(spec.smooth) > 1:
        scores = scores.rolling(int(spec.smooth), min_periods=1).mean()
    S = scores.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    E = eligible.reindex(index=idx, columns=cols).fillna(False).to_numpy(dtype=bool)
    B = None
    if beta is not None:
        B = beta.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    F = None
    if funding is not None and (spec.fund_excl_short > 0 or spec.fund_excl_all > 0):
        F = funding.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    btc_idx = cols.get_loc("BTCUSDT") if "BTCUSDT" in cols else None
    T, N = S.shape
    H = np.zeros((T, N))
    held = np.zeros(N)
    prev_valid = False
    for t in range(T):
        s, m = S[t], E[t]
        ok = np.isfinite(s) & m
        if int(ok.sum()) >= spec.min_names:
            tgt = _base_target(s, m, spec.mode, spec.min_names)
            if F is not None:
                tgt = _apply_funding_filter(tgt, F[t], spec)
            if spec.cap is not None:
                tgt = _cap_weights(tgt, spec.cap, ok)
            if spec.beta_neutral and B is not None:
                tgt = _beta_hedge(tgt, B[t], btc_idx)
            is_reb = (t % max(1, int(spec.rebalance)) == 0) or (not prev_valid)
            if is_reb:
                if spec.band > 0.0:
                    delta = tgt - held
                    delta = np.where(np.abs(delta) < spec.band, 0.0, delta)
                    new = held + delta
                    den = np.abs(new).sum()
                    held = new / den if den > 0 else new
                elif spec.alpha < 1.0:
                    held = spec.alpha * tgt + (1.0 - spec.alpha) * held
                else:
                    held = tgt
            prev_valid = True
        else:
            held = np.zeros(N)
            prev_valid = False
        H[t] = held
    return pd.DataFrame(H, index=idx, columns=cols)


# ----------------------------------------------------------------------------- pass 2
def vol_scale(held: pd.DataFrame, closes: pd.DataFrame, spec: PortSpec) -> pd.Series:
    """Facteur k_t (causal) de vol targeting ; 1.0 si vol_target est None."""
    if spec.vol_target is None or spec.vol_target <= 0:
        return pd.Series(1.0, index=closes.index)
    H = held.reindex(index=closes.index, columns=closes.columns).fillna(0.0).to_numpy(dtype=float)
    ret_prev = closes.pct_change().fillna(0.0).reindex(index=closes.index).to_numpy(dtype=float)
    T = H.shape[0]
    r = np.full(T, np.nan)
    expo = np.abs(H).sum(axis=1)
    for t in range(1, T):
        if expo[t - 1] > 0:
            r[t] = float(np.dot(H[t - 1], ret_prev[t]))
    s = pd.Series(r, index=closes.index)
    sig = s.rolling(int(spec.vol_lookback), min_periods=int(spec.vol_min_obs)).std() * np.sqrt(VOL_DAYS)
    k = (float(spec.vol_target) / sig).clip(upper=float(spec.k_max)).fillna(0.0)
    return k.clip(lower=0.0)


def build_weights(scores: pd.DataFrame, eligible: pd.DataFrame, closes: pd.DataFrame,
                  spec: PortSpec, beta: pd.DataFrame | None = None,
                  funding: pd.DataFrame | None = None) -> pd.DataFrame:
    """Poids finaux (DataFrame ts x symbol) : pass 1 + vol targeting."""
    held = held_weights(scores, eligible, spec, beta=beta, funding=funding).reindex(
        index=closes.index, columns=closes.columns).fillna(0.0)
    k = vol_scale(held, closes, spec)
    w = held.mul(k, axis=0)
    return w.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
