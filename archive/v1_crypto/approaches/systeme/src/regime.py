"""Détecteur de régime causal : HMM gaussien 2–3 états (EM maison) ou seuils vol/tendance.

Règles :
- le HMM est **ajusté sur la fenêtre train seule** de chaque fold ;
- les probabilités d'état sont obtenues par **filtrage forward** (p(state_t | y_1..t)),
  jamais par lissage Viterbi/smoothing (non causal) ;
- les états sont ordonnés par volatilité croissante (dernier état = vol haute) ;
- l'observation est [rendement de marché equal-weight, log(vol 20 j annualisée)].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOG2PI = float(np.log(2.0 * np.pi))


def _lse(a, axis):
    a = np.asarray(a, float)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def _lse_scalar(a) -> float:
    a = np.asarray(a, float).ravel()
    m = float(np.max(a))
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(np.exp(a - m))))


def _emission_logprob(X: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Log-densités gaussiennes diagonales (T,K). Lignes non finies → 0 (non informatives)."""
    X = np.asarray(X, float)
    T, D = X.shape
    K = mu.shape[0]
    out = np.zeros((T, K))
    valid = np.isfinite(X).all(axis=1)
    Xv = X[valid]
    for k in range(K):
        diff = Xv - mu[k]
        out[valid, k] = -0.5 * (D * LOG2PI + np.sum(np.log(var[k]))
                                + np.sum(diff * diff / var[k], axis=1))
    return out


def _forward_backward(logB: np.ndarray, pi: np.ndarray, A: np.ndarray):
    T, K = logB.shape
    logA = np.log(np.clip(A, 1e-300, None))
    logpi = np.log(np.clip(pi, 1e-300, None))
    la = np.empty((T, K))
    c = np.zeros(T)
    la[0] = logpi + logB[0]
    c[0] = _lse_scalar(la[0])
    la[0] -= c[0]
    for t in range(1, T):
        la[t] = logB[t] + _lse(la[t - 1][:, None] + logA, axis=0)
        c[t] = _lse_scalar(la[t])
        la[t] -= c[t]
    lb = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        lb[t] = _lse(logA + (logB[t + 1] + lb[t + 1])[None, :], axis=1)
        lb[t] -= _lse_scalar(lb[t])
    lp = la + lb
    lp -= _lse(lp, axis=1)[:, None]
    gamma = np.exp(lp)
    xis = np.zeros((K, K))
    for t in range(T - 1):
        x = la[t][:, None] + logA + (logB[t + 1] + lb[t + 1])[None, :]
        x = x - _lse_scalar(x)
        xis += np.exp(x)
    return gamma, xis, float(c.sum())


def fit_gaussian_hmm(X: np.ndarray, n_states: int = 2, max_iter: int = 200,
                     tol: float = 1e-5, seed: int = 0, min_var: float = 1e-4) -> dict:
    """EM gaussien diagonal pour HMM à ``n_states`` états (init déterministe par quantiles).

    seed != 0 ajoute un bruit de Dirichlet (10 %) sur les responsabilités initiales
    (utilisé pour la réplication multi-seeds). Lignes non finies ignorées.
    """
    X = np.asarray(X, float)
    valid = np.isfinite(X).all(axis=1)
    Xv = X[valid]
    T, D = Xv.shape
    rng = np.random.default_rng(int(seed))
    feat = Xv[:, -1] if D > 1 else Xv[:, 0]
    ranks = np.argsort(np.argsort(feat, kind="mergesort"))
    bins = np.minimum((ranks * n_states) // T, n_states - 1)
    resp = np.zeros((T, n_states))
    resp[np.arange(T), bins] = 1.0
    resp = 0.999 * resp + 0.001 / n_states
    if int(seed) != 0:
        resp = 0.9 * resp + 0.1 * rng.dirichlet(np.ones(n_states) * 20.0, size=T)

    nk = resp.sum(0) + 1e-9
    pi = np.clip(nk / T, 1e-4, None)
    pi = pi / pi.sum()
    mu = (resp.T @ Xv) / nk[:, None]
    var = np.empty_like(mu)
    for k in range(n_states):
        diff = Xv - mu[k]
        var[k] = np.sum(resp[:, k:k + 1] * diff * diff, axis=0) / nk[k]
    var = np.clip(var, min_var, None)
    A = np.full((n_states, n_states), 0.02 / max(1, n_states - 1))
    np.fill_diagonal(A, 0.98)

    prev_ll = -np.inf
    ll = -np.inf
    it = 0
    for it in range(int(max_iter)):
        logB = _emission_logprob(Xv, mu, var)
        gamma, xis, ll = _forward_backward(logB, pi, A)
        nk = gamma.sum(0) + 1e-9
        pi = np.clip(gamma[0], 1e-4, None)
        pi = pi / pi.sum()
        mu = (gamma.T @ Xv) / nk[:, None]
        var = np.empty_like(mu)
        for k in range(n_states):
            diff = Xv - mu[k]
            var[k] = np.sum(gamma[:, k:k + 1] * diff * diff, axis=0) / nk[k]
        var = np.clip(var, min_var, None)
        rows = xis.sum(axis=1, keepdims=True)
        A = np.where(rows > 1e-9, xis / np.maximum(rows, 1e-9), 1.0 / n_states)
        A = np.clip(A, 1e-4, None)
        A = A / A.sum(axis=1, keepdims=True)
        if it > 5 and (ll - prev_ll) < tol:
            break
        prev_ll = ll
    return {"mu": mu, "var": var, "pi": pi, "A": A, "n_states": int(n_states),
            "loglik": float(ll), "n_iter": int(it + 1)}


def hmm_filter_probs(X: np.ndarray, params: dict) -> np.ndarray:
    """Probabilités filtrées causales p(state_t | y_1..t) — forward seul, pas de smoothing."""
    logB = _emission_logprob(X, params["mu"], params["var"])
    T, K = logB.shape
    logA = np.log(np.clip(params["A"], 1e-300, None))
    logpi = np.log(np.clip(params["pi"], 1e-300, None))
    la = np.empty((T, K))
    la[0] = logpi + logB[0]
    la[0] -= _lse_scalar(la[0])
    for t in range(1, T):
        la[t] = logB[t] + _lse(la[t - 1][:, None] + logA, axis=0)
        la[t] -= _lse_scalar(la[t])
    return np.exp(la)


def build_regime_features(data: dict):
    """Observation HMM (T,2) [mret, log mvol] + tendance 20 j + mvol brut."""
    mret = data["mret"].fillna(0.0).to_numpy(dtype=float)
    mvol = data["mvol"].to_numpy(dtype=float)
    logvol = np.where(np.isfinite(mvol) & (mvol > 0), np.log(np.maximum(mvol, 1e-9)), np.nan)
    obs = np.column_stack([mret, logvol])
    trend = pd.Series(mret).rolling(20, min_periods=20).sum().to_numpy()
    return obs, trend, mvol


def fold_regime_models(obs: np.ndarray, trend: np.ndarray, mvol: np.ndarray, splits,
                       kind: str = "hmm", n_states: int = 2, seed: int = 0,
                       thresh_mode: str = "rolling") -> list[dict]:
    """Par fold : ajuste le détecteur sur [tr_s,tr_e) et produit les probas d'état.

    Retour : liste de dicts avec ``train_probs`` (Ttr × K) et ``live_probs`` covering
    [tr_e, te_e) (embargo 7 j + fenêtre test 90 j), états ordonnés vol croissante.
    """
    mvol = np.asarray(mvol, float)
    trend = np.asarray(trend, float)
    out = []
    for tr_s, tr_e, te_s, te_e in splits:
        if kind == "hmm":
            Xtr = obs[tr_s:tr_e]
            v = np.isfinite(Xtr).all(axis=1)
            mu0 = np.nanmean(Xtr[v], axis=0)
            sd0 = np.nanstd(Xtr[v], axis=0) + 1e-9
            Ztr = (Xtr - mu0) / sd0
            Zall = (obs[tr_s:te_e] - mu0) / sd0
            params = fit_gaussian_hmm(Ztr, n_states=n_states, seed=seed)
            order = np.argsort(params["mu"][:, -1])  # vol croissante
            probs_all = hmm_filter_probs(Zall, params)[:, order]
            tr_probs = probs_all[: tr_e - tr_s]
            live_probs = probs_all[tr_e - tr_s:]
            extra = {"params": params, "order": order}
        elif kind == "threshold":
            if thresh_mode == "train":
                thr = float(np.nanmedian(mvol[tr_s:tr_e]))
            elif thresh_mode == "rolling":
                thr = pd.Series(mvol).rolling(365, min_periods=180).median().to_numpy()
            else:
                raise ValueError(f"thresh_mode inconnu: {thresh_mode!r}")
            high = (mvol > thr).astype(float)
            high[~np.isfinite(mvol)] = 0.0
            if n_states == 2:
                probs = np.column_stack([1.0 - high, high])
            elif n_states == 4:
                down = (trend <= 0).astype(float)
                state = (high * 2.0 + down).astype(int)
                state[~np.isfinite(mvol)] = 0
                probs = np.zeros((len(mvol), 4))
                probs[np.arange(len(mvol)), state] = 1.0
            else:
                raise ValueError("threshold: n_states ∈ {2,4}")
            tr_probs = probs[tr_s:tr_e]
            live_probs = probs[tr_e:te_e]
            extra = {"threshold": thr if not np.isscalar(thr) else thr}
        else:
            raise ValueError(f"kind inconnu: {kind!r}")
        out.append({"tr_s": int(tr_s), "tr_e": int(tr_e), "te_s": int(te_s), "te_e": int(te_e),
                    "train_probs": tr_probs, "live_probs": live_probs, **extra})
    return out


def regime_label_frame(folds: list[dict], dates, n_states: int) -> pd.DataFrame:
    """Assemble les probas live [tr_e, te_e) sur l'axe des dates (NaN avant le 1er fold)."""
    K = int(n_states)
    probs = np.full((len(dates), K), np.nan)
    for f in folds:
        probs[f["tr_e"]:f["te_e"]] = f["live_probs"]
    return pd.DataFrame(probs, index=dates, columns=[f"s{k}" for k in range(K)])
