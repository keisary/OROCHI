"""Environnement de portefeuille A6 (episode = bloc glissant de 365 jours).

Convention identique au moteur OROCHI (``socle/backtest/engine.py``) :
- a la cloture de t, l'agent choisit w_t avec l'information <= t ;
- rendement brut = sum_i w_t,i * (close[t+1]/close[t] - 1) ;
- cout = 6 bps * sum_i |w_t,i - w_{t-1,i}| (sorties d'univers comprises) ;
- funding = sum_i w_t,i * funding[t,i] (positif = paye par les longs) ;
- r_net = brut - cout - funding.

Deep-dive v2 : execution optionnelle ``smooth`` (w_exec = w_prev + kappa*(w_cible - w_prev)),
plafond de concentration ``cap`` (projection |w_i| <= cap, dollar-neutre, |w|1 = 1),
et shaping de recompense : ``risk_aversion * var_scale * r_net^2``, ``hhi_penalty * sum w^2``,
``dd_penalty * drawdown`` (equity de l'episode), ``turn_penalty * turnover``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import COST_BPS, RISK_AVERSION, Dataset


@dataclass
class FoldTensors:
    features: torch.Tensor   # [T, K, F]
    ret_next: torch.Tensor   # [T, K]
    funding: torch.Tensor    # [T, K]
    elig: torch.Tensor       # [T, K] float 0/1 (masque des slots reels)
    sym_index: torch.Tensor  # [T, K] long (indice symbole dans ds.symbols, 0 pour padding)
    n_symbols: int
    dates: list              # dates (str) des T lignes


def make_fold_tensors(ds: Dataset, start: int, end: int,
                      device: str | torch.device = "cpu", top: int | None = None) -> FoldTensors:
    sl = slice(int(start), int(end))
    elig = ds.elig[sl]
    T = elig.shape[0]
    K = int(max(1, elig.sum(axis=1).max()))
    if top is not None:
        K = min(K, int(top))
    K = min(K, ds.features.shape[1])
    feat = torch.zeros((T, K, ds.features.shape[2]), dtype=torch.float32, device=device)
    ret = torch.zeros((T, K), dtype=torch.float32, device=device)
    fund = torch.zeros((T, K), dtype=torch.float32, device=device)
    mask = torch.zeros((T, K), dtype=torch.float32, device=device)
    symidx = torch.zeros((T, K), dtype=torch.long, device=device)
    for i in range(T):
        idx = [int(j) for j in np.flatnonzero(elig[i])][:K]
        n = len(idx)
        if n:
            feat[i, :n] = torch.as_tensor(np.array(ds.features[start + i, idx], dtype=np.float32), device=device)
            ret[i, :n] = torch.as_tensor(np.array(ds.ret_next[start + i, idx], dtype=np.float32), device=device)
            fund[i, :n] = torch.as_tensor(np.array(ds.funding[start + i, idx], dtype=np.float32), device=device)
            mask[i, :n] = 1.0
            symidx[i, :n] = torch.as_tensor(idx, dtype=torch.long, device=device)
    return FoldTensors(
        features=feat, ret_next=ret, funding=fund, elig=mask, sym_index=symidx,
        n_symbols=ds.features.shape[1],
        dates=[str(d.date()) for d in ds.dates[sl]],
    )


def scatter_slots_to_full(w_slots: torch.Tensor, fold: FoldTensors, t: int) -> torch.Tensor:
    """w_slots [K] -> poids pleins [N] (0 hors univers)."""
    full = torch.zeros(fold.n_symbols, device=w_slots.device, dtype=w_slots.dtype)
    m = fold.elig[t]
    valid = m > 0
    if valid.any():
        full[fold.sym_index[t][valid]] = w_slots[valid]
    return full


def _project_capped_simplex(x: torch.Tensor, cap: float, total: float, iters: int = 60) -> torch.Tensor:
    """Projection de x (>=0) sur {0 <= y <= cap, sum y = total} par bisection sur tau."""
    lo = -float(x.max()) - 1.0
    hi = float(total) + 1.0
    for _ in range(int(iters)):
        tau = 0.5 * (lo + hi)
        s = float(torch.clamp(x + tau, 0.0, cap).sum())
        if s < total:
            lo = tau
        else:
            hi = tau
    return torch.clamp(x + 0.5 * (lo + hi), 0.0, cap)


def project_cap_slots(w: torch.Tensor, mask: torch.Tensor, cap: float) -> torch.Tensor:
    """Projection : |w_i| <= cap, somme nulle, |w|1 = 1 sur les slots eligibles.

    Chaque jambe (long / short = signe des poids centres) est projetee sur le simplexe
    plafonne de masse 0.5 (bisection). Si une jambe a trop peu de noms pour le cap
    (n_side * cap < 0.5), le cap n'est pas realisable : meilleur effort (clip).
    """
    m = mask.to(w.dtype)
    cnt = m.sum().clamp(min=1.0)
    cap = float(cap)
    a = (w - w.sum() / cnt) * m
    out = torch.zeros_like(a)
    long_mask = (a > 0) & (m > 0)
    short_mask = (a < 0) & (m > 0)
    if bool(long_mask.any()):
        x = a[long_mask].clamp(min=0.0)
        if int(long_mask.sum()) * cap < 0.5 - 1e-9:
            out[long_mask] = x.clamp(max=cap)
        else:
            out[long_mask] = _project_capped_simplex(x, cap, 0.5)
    if bool(short_mask.any()):
        x = (-a[short_mask]).clamp(min=0.0)
        if int(short_mask.sum()) * cap < 0.5 - 1e-9:
            out[short_mask] = -x.clamp(max=cap)
        else:
            out[short_mask] = -_project_capped_simplex(x, cap, 0.5)
    return out * m


class PortfolioEnv:
    """Environnement deterministe d'un bloc de T jours (recompense nette de couts+funding)."""

    def __init__(self, fold: FoldTensors, cost_bps: float = COST_BPS,
                 risk_aversion: float = RISK_AVERSION, smooth: float = 1.0,
                 cap: float | None = None, var_scale: float = 1.0,
                 hhi_penalty: float = 0.0, dd_penalty: float = 0.0,
                 turn_penalty: float = 0.0):
        if fold.features.ndim != 3:
            raise ValueError("fold.features doit etre [T, N, F]")
        self.fold = fold
        self.T = int(fold.features.shape[0])
        self.K = int(fold.features.shape[1])
        self.cost_rate = float(cost_bps) / 10_000.0
        self.risk_aversion = float(risk_aversion)
        self.smooth = float(smooth)
        self.cap = None if cap is None else float(cap)
        self.var_scale = float(var_scale)
        self.hhi_penalty = float(hhi_penalty)
        self.dd_penalty = float(dd_penalty)
        self.turn_penalty = float(turn_penalty)
        self.device = fold.features.device
        self.reset()

    def reset(self):
        self.t = 0
        self.w_prev_full = torch.zeros(self.fold.n_symbols, device=self.device)
        self.eq = 1.0
        self.peak = 1.0
        return self._obs()

    def _obs(self):
        if self.t >= self.T:
            return (torch.zeros((self.K, self.fold.features.shape[2]), device=self.device),
                    torch.zeros(self.K, device=self.device),
                    torch.zeros(self.K, device=self.device))
        m = self.fold.elig[self.t]
        w_prev_slots = self.w_prev_full[self.fold.sym_index[self.t]] * m
        return self.fold.features[self.t], m, w_prev_slots

    def step(self, w_slots: torch.Tensor):
        """w_slots : poids cibles [K] (|w|=1, dollar-neutres, 0 sur les slots padding)."""
        t = self.t
        if t >= self.T:
            raise RuntimeError("episode termine : appeler reset()")
        m = self.fold.elig[t]
        w_tgt = w_slots * m
        w_prev_slots = self.w_prev_full[self.fold.sym_index[t]] * m
        if self.smooth < 1.0:
            w = w_prev_slots + self.smooth * (w_tgt - w_prev_slots)
        else:
            w = w_tgt
        if self.cap is not None:
            w = project_cap_slots(w, m, self.cap)
        w = w * m
        gross = (w * self.fold.ret_next[t]).sum()
        turn_in = (w - w_prev_slots).abs().sum()
        turn_out = self.w_prev_full.abs().sum() - w_prev_slots.abs().sum()
        turn = turn_in + turn_out
        fee = self.cost_rate * turn
        fund = (w * self.fold.funding[t]).sum()
        r_net = gross - fee - fund
        reward = r_net - self.risk_aversion * self.var_scale * r_net * r_net
        if self.hhi_penalty:
            reward = reward - self.hhi_penalty * (w * w).sum()
        if self.turn_penalty:
            reward = reward - self.turn_penalty * turn
        self.eq = self.eq * (1.0 + float(r_net))
        self.peak = max(self.peak, self.eq)
        dd = 0.0 if self.peak <= 0 else max(0.0, 1.0 - self.eq / self.peak)
        if self.dd_penalty:
            reward = reward - self.dd_penalty * dd
        self.w_prev_full = scatter_slots_to_full(w, self.fold, t)
        self.t += 1
        done = self.t >= self.T
        info = {"r_net": r_net, "turnover": turn, "gross": gross, "fee": fee, "funding": fund,
                "w": w, "dd": dd}
        return self._obs(), reward, done, info


@torch.no_grad()
def rollout_deterministic(actor, fold: FoldTensors, cost_bps: float = COST_BPS,
                          risk_aversion: float = RISK_AVERSION, w0: torch.Tensor | None = None,
                          **env_kwargs):
    """Deroule la politique deterministe ; retourne (w_slots executes [T,K], rewards, r_net, turnover, sym_index)."""
    env = PortfolioEnv(fold, cost_bps=cost_bps, risk_aversion=risk_aversion, **env_kwargs)
    if w0 is not None:
        env.w_prev_full = w0.to(env.device)
    ws, rews, rnets, turns = [], [], [], []
    x, m, w_prev = env._obs()
    for _ in range(env.T):
        w_target = actor.act(x, w_prev, m)
        (x, m, w_prev), r, done, info = env.step(w_target)
        ws.append(info["w"])
        rews.append(r)
        rnets.append(info["r_net"])
        turns.append(info["turnover"])
        if done:
            break
    return (torch.stack(ws), torch.stack(rews), torch.stack(rnets),
            torch.stack(turns), fold.sym_index)


def slots_to_full_weights(w_slots: torch.Tensor, fold: FoldTensors) -> torch.Tensor:
    """[T, K] -> [T, N] plein."""
    T = w_slots.shape[0]
    out = torch.zeros((T, fold.n_symbols), device=w_slots.device, dtype=w_slots.dtype)
    for t in range(T):
        out[t] = scatter_slots_to_full(w_slots[t], fold, t)
    return out
