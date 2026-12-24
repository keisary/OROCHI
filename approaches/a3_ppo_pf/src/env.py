"""A3 PPO-PF — environnement de portefeuille : récompense = rendement net open→open − coûts.

À la date de décision d (clôture de t) l'agent choisit w_t ; exécution à l'open de la barre
suivante d+1 ; la position est portée jusqu'à l'open de d+1+stride (rendement RF). Coût sur
|Δw| × (½ spread à d+1 + 0,5 bp) / 1e4.
"""

from __future__ import annotations

import numpy as np

from approaches.a3_ppo_pf.src.data import Steps


class PortfolioEnv:
    """Episode = séquence des K étapes de décision d'un bloc (fold)."""

    def __init__(self, steps: Steps, cost_mult: float = 1.0):
        self.steps = steps
        self.K = len(steps.idx)
        self.S = len(steps.symbols)
        self.mask = steps.mask.astype(np.float32)
        self.RF = np.nan_to_num(steps.RF, nan=0.0).astype(np.float32)
        self.SP = np.nan_to_num(steps.SP, nan=0.0).astype(np.float32)
        self.cost_mult = float(cost_mult)
        self.t = 0
        self.w_prev = np.zeros(self.S, dtype=np.float32)

    def reset(self):
        self.t = 0
        self.w_prev = np.zeros(self.S, dtype=np.float32)
        return self.obs()

    def obs(self):
        return self.steps.X[self.t], self.mask[self.t], self.w_prev

    def step(self, w: np.ndarray):
        m = self.mask[self.t]
        w = np.asarray(w, dtype=np.float32) * m
        gross = float((w * self.RF[self.t]).sum())
        dw = np.abs(w - self.w_prev) * m
        turnover = float(dw.sum())
        cost = float((dw * (self.cost_mult * (0.5 * self.SP[self.t] + 0.5))).sum() * 1e-4)
        r_net = gross - cost
        self.w_prev = w
        self.t += 1
        done = self.t >= self.K
        obs = None if done else self.obs()
        return obs, r_net, done, {"gross": gross, "cost": cost, "turnover": turnover, "w": w}


def episode_returns(weights: np.ndarray, steps: Steps, cost_mult: float = 1.0) -> dict:
    """Évalue une séquence de poids (K, S) sur des étapes : rendements nets pas à pas."""
    K, S = len(steps.idx), len(steps.symbols)
    mask = steps.mask.astype(np.float32)
    rf = np.nan_to_num(steps.RF, nan=0.0).astype(np.float32)
    sp = np.nan_to_num(steps.SP, nan=0.0).astype(np.float32)
    w = np.asarray(weights, dtype=np.float32) * mask
    w_prev = np.zeros((K, S), dtype=np.float32)
    w_prev[1:] = w[:-1]
    gross = (w * rf).sum(axis=1)
    dw = np.abs(w - w_prev) * mask
    turnover = dw.sum(axis=1)
    cost = (dw * (cost_mult * (0.5 * sp + 0.5))).sum(axis=1) * 1e-4
    return {"returns": gross - cost, "gross": gross, "cost": cost, "turnover": turnover, "weights": w}
