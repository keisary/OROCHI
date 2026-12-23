"""Environnement de portefeuille A6 (episode = bloc glissant de 365 jours).

Convention identique au moteur OROCHI (``socle/backtest/engine.py``) :
- a la cloture de t, l'agent choisit w_t avec l'information <= t ;
- rendement brut = sum_i w_t,i * (close[t+1]/close[t] - 1) ;
- cout = 6 bps * sum_i |w_t,i - w_{t-1,i}| (sorties d'univers comprises) ;
- funding = sum_i w_t,i * funding[t,i] (positif = paye par les longs) ;
- r_net = brut - cout - funding ; recompense = r_net - lambda * r_net^2.

Optimisation : seuls les K <= 50 actifs eligibles du jour sont representes
(slots padded, masque). Les poids sont scatters vers les N symboles pour le backtest.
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


class PortfolioEnv:
    """Environnement deterministe d'un bloc de T jours (recompense nette de couts+funding)."""

    def __init__(self, fold: FoldTensors, cost_bps: float = COST_BPS,
                 risk_aversion: float = RISK_AVERSION):
        if fold.features.ndim != 3:
            raise ValueError("fold.features doit etre [T, N, F]")
        self.fold = fold
        self.T = int(fold.features.shape[0])
        self.K = int(fold.features.shape[1])
        self.cost_rate = float(cost_bps) / 10_000.0
        self.risk_aversion = float(risk_aversion)
        self.device = fold.features.device
        self.reset()

    def reset(self):
        self.t = 0
        self.w_prev_full = torch.zeros(self.fold.n_symbols, device=self.device)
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
        w = w_slots * m
        w_prev_slots = self.w_prev_full[self.fold.sym_index[t]] * m
        gross = (w * self.fold.ret_next[t]).sum()
        turn_in = (w - w_prev_slots).abs().sum()
        turn_out = self.w_prev_full.abs().sum() - w_prev_slots.abs().sum()
        turn = turn_in + turn_out
        fee = self.cost_rate * turn
        fund = (w * self.fold.funding[t]).sum()
        r_net = gross - fee - fund
        reward = r_net - self.risk_aversion * r_net * r_net
        self.w_prev_full = scatter_slots_to_full(w, self.fold, t)
        self.t += 1
        done = self.t >= self.T
        info = {"r_net": r_net, "turnover": turn, "gross": gross, "fee": fee, "funding": fund}
        return self._obs(), reward, done, info


@torch.no_grad()
def rollout_deterministic(actor, fold: FoldTensors, cost_bps: float = COST_BPS,
                          risk_aversion: float = RISK_AVERSION, w0: torch.Tensor | None = None):
    """Deroule la politique deterministe ; retourne (w_slots [T,K], rewards, r_net, turnover, sym_index)."""
    env = PortfolioEnv(fold, cost_bps=cost_bps, risk_aversion=risk_aversion)
    if w0 is not None:
        env.w_prev_full = w0.to(env.device)
    ws, rews, rnets, turns = [], [], [], []
    x, m, w_prev = env._obs()
    for _ in range(env.T):
        w = actor.act(x, w_prev, m)
        ws.append(w)
        (x, m, w_prev), r, done, info = env.step(w)
        rews.append(r)
        rnets.append(info["r_net"])
        turns.append(info["turnover"])
        if done:
            break
    return (torch.stack(ws), torch.stack(rews), torch.stack(rnets),
            torch.stack(turns), fold.sym_index)


def slots_to_full_weights(w_slots: torch.Tensor, fold: FoldTensors) -> torch.Tensor:
    """[T, K] -> [T, N] plein (numpy non requis)."""
    T = w_slots.shape[0]
    out = torch.zeros((T, fold.n_symbols), device=w_slots.device, dtype=w_slots.dtype)
    for t in range(T):
        out[t] = scatter_slots_to_full(w_slots[t], fold, t)
    return out
