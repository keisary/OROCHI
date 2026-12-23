"""Gating / mixture of experts : allocation aux experts conditionnelle au régime.

Hiérarchie (H-MoE) : régime (HMM ou seuils, causal, fit sur train) → poids d'experts
estimés **sur la fenêtre train seule** (Sharpe journalier net par état, partie positive,
normalisée), shrinkés vers l'allocation pooled du train, puis appliqués aux poids par actif
des experts. Aucune information de la fenêtre test n'entre dans l'estimation du gating.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def static_weights(experts: dict[str, pd.DataFrame], alloc: dict[str, float]) -> pd.DataFrame:
    """Combinaison linéaire fixe des experts (alloc sum ≤ 1 ; le reste = cash)."""
    out = None
    for e, wt in alloc.items():
        if float(wt) == 0.0:
            continue
        if e not in experts:
            raise KeyError(f"expert inconnu: {e!r}")
        term = float(wt) * experts[e]
        out = term if out is None else out + term
    if out is None:
        raise ValueError("static_weights: allocation vide")
    return out.fillna(0.0)


def _score_alloc(r: pd.DataFrame, mask: np.ndarray, allow_cash: bool = True,
                 min_days: int = 20) -> np.ndarray:
    """Allocation ∝ Sharpe journalier positif de chaque expert sur les jours du masque."""
    E = r.shape[1]
    n = int(np.asarray(mask).sum())
    if n < int(min_days):
        return np.ones(E) / E
    vals = np.zeros(E)
    for e in range(E):
        x = r.iloc[np.asarray(mask), e].to_numpy(float)
        x = x[np.isfinite(x)]
        if len(x) < 2:
            continue
        sd = float(x.std(ddof=1))
        if sd > 1e-12:
            vals[e] = max(0.0, float(x.mean()) / sd)
    if vals.sum() <= 1e-12:
        return np.zeros(E) if allow_cash else np.ones(E) / E
    return vals / vals.sum()


def learn_fold_gates(expert_rets: pd.DataFrame, fold: dict, n_states: int,
                     shrink: float = 0.3, min_days: int = 20,
                     allow_cash: bool = True) -> np.ndarray:
    """Gates (K × E) estimés sur le train du fold, état par état.

    - état d'un jour = argmax des probas filtrées de train ;
    - allocation d'état = parties positives des Sharpes nets des experts dans l'état ;
    - état trop peu peuplé (< min_days) → allocation pooled du train ;
    - shrinkage : g_state = (1−λ)·g_state + λ·g_pooled ;
    - si aucun expert n'a de Sharpe > 0 dans l'état → allocation nulle (cash) si allow_cash.
    """
    tr_s, tr_e = int(fold["tr_s"]), int(fold["tr_e"])
    tp = np.asarray(fold["train_probs"], float)
    state_of_day = tp.argmax(axis=1)
    rtr = expert_rets.iloc[tr_s:tr_e].reset_index(drop=True)
    E = rtr.shape[1]
    global_alloc = _score_alloc(rtr, np.ones(len(rtr), dtype=bool), allow_cash, min_days)
    gates = np.zeros((int(n_states), E))
    for s in range(int(n_states)):
        mask = state_of_day == s
        if int(mask.sum()) < int(min_days):
            g_s = global_alloc
        else:
            g_s = _score_alloc(rtr, mask, allow_cash, min_days)
        g = (1.0 - float(shrink)) * g_s + float(shrink) * global_alloc
        gates[s] = g
    return gates


def gated_weights(experts: dict[str, pd.DataFrame], expert_rets: pd.DataFrame,
                  folds: list[dict], dates: pd.DatetimeIndex, columns,
                  n_states: int, warmup_alloc: dict[str, float] | None = None,
                  shrink: float = 0.3, min_days: int = 20, allow_cash: bool = True
                  ) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Poids composites gated sur tout l'axe temporel.

    - avant le 1er ``tr_e`` : combinaison fixe ``warmup_alloc`` (pré-OOS, non évaluée,
      sert d'historique à l'overlay) ;
    - pour chaque fold : rows [tr_e, te_e) = Σ_e (p_live(t)·gates)_e · w_e(t).
    """
    names = list(experts)
    T, N = len(dates), len(columns)
    mats = np.stack([
        experts[e].reindex(index=dates, columns=columns).fillna(0.0).to_numpy(float)
        for e in names
    ], axis=0)  # (E,T,N)
    out = np.zeros((T, N))
    first_tr_e = int(folds[0]["tr_e"]) if folds else T
    if warmup_alloc is not None and first_tr_e > 0:
        wv = np.zeros(len(names))
        for i, e in enumerate(names):
            wv[i] = float(warmup_alloc.get(e, 0.0))
        out[:first_tr_e] = np.tensordot(wv, mats[:, :first_tr_e, :], axes=([0], [0]))
    gates_log = []
    for fold in folds:
        gates = learn_fold_gates(expert_rets[names], fold, n_states, shrink, min_days, allow_cash)
        gates_log.append(gates)
        live = np.asarray(fold["live_probs"], float)  # (L,K)
        w_eff = live @ gates  # (L,E)
        seg = mats[:, fold["tr_e"]:fold["te_e"], :]
        out[fold["tr_e"]:fold["te_e"]] = np.einsum("le,eln->ln", w_eff, seg)
    return pd.DataFrame(out, index=dates, columns=columns), gates_log
