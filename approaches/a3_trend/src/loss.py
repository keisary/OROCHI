"""Perte A3 : Sharpe annualise differentiable du portefeuille net de couts.

r_net,t = somme_i w_t,i * fwd_t,i
          - cost_rate * somme_i |w_t,i - w_{t-1,i}|
          - somme_i w_t,i * funding_t,i
loss = -Sharpe(r_net) * sqrt(365) + lambda * mean(turnover)

Le tout est differentiable par rapport aux scores (donc aux sorties du LSTM).
"""
from __future__ import annotations

import math

import torch

from .model import scores_to_weights

COST_RATE = (5.0 + 1.0) / 10_000.0  # taker 5 bps + slippage 1 bp
TURNOVER_PENALTY = 0.0005


def dv_sharpe_loss(scores: torch.Tensor, elig: torch.Tensor, fwd: torch.Tensor,
                   fund: torch.Tensor, cost_rate: float = COST_RATE,
                   turnover_penalty: float = TURNOVER_PENALTY,
                   periods: int = 365, eps: float = 1e-8) -> tuple[torch.Tensor, dict]:
    """Retourne (loss, composantes). scores/elig/fwd/fund : (T, S)."""
    w = scores_to_weights(scores, elig, eps=eps)
    gross = (w * fwd).sum(dim=1)
    prev = torch.cat([torch.zeros(1, w.shape[1], dtype=w.dtype, device=w.device), w[:-1]], dim=0)
    turn = (w - prev).abs().sum(dim=1)
    fees = cost_rate * turn
    fcost = (w * fund).sum(dim=1)
    net = gross - fees - fcost
    sd = net.std(unbiased=False) + eps
    sharpe = net.mean() / sd * math.sqrt(periods)
    loss = -sharpe + turnover_penalty * turn.mean()
    return loss, {
        "sharpe": sharpe.detach(),
        "turnover": turn.mean().detach(),
        "gross_mean": gross.mean().detach(),
        "net_mean": net.mean().detach(),
    }
