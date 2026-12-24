"""A3 PPO-PF — acteur-critique PPO : encodeur par instrument partagé → scores → poids |w|₁=1
dollar-neutres (tanh + centrage + normalisation), persistance α·w_prev, critique poolé."""

from __future__ import annotations

import math

import torch
from torch import nn


def scores_to_weights(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """tanh → centrage dollar-neutre → normalisation |w|₁ = 1 (0 hors masque)."""
    m = mask.to(scores.dtype)
    a = torch.tanh(scores) * m
    cnt = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    b = (a - a.sum(dim=-1, keepdim=True) / cnt) * m
    den = b.abs().sum(dim=-1, keepdim=True)
    return torch.where(den > 1e-8, b / den.clamp(min=1e-8), torch.zeros_like(b))


def gaussian_logp(z: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log-probabilité gaussienne sommée sur les instruments présents."""
    std = log_std.exp()
    lp = -0.5 * ((z - mean) / std) ** 2 - log_std - 0.5 * math.log(2.0 * math.pi)
    return (lp * mask.to(lp.dtype)).sum(dim=-1)


class ActorCritic(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden: int = 32,
        n_layers: int = 1,
        init_log_std: float = -1.0,
        init_alpha: float = 2.0,
        head_init_std: float = 0.05,
    ):
        super().__init__()
        self.hidden = int(hidden)
        layers: list[nn.Module] = [nn.Linear(n_features, hidden), nn.Tanh()]
        for _ in range(int(n_layers) - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        self.encoder = nn.Sequential(*layers)
        self.actor_head = nn.Linear(hidden, 1)
        self.critic = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.tensor(float(init_log_std)))
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.normal_(self.actor_head.weight, std=float(head_init_std))
        nn.init.zeros_(self.actor_head.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x (..., S, F) → h (..., S, H)."""
        *lead, n, f = x.shape
        h = self.encoder(x.reshape(-1, f))
        return h.reshape(*lead, n, self.hidden)

    def _score_from_h(self, h: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
        return self.actor_head(h).squeeze(-1) + self.alpha * w_prev

    def scores(self, x: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
        return self._score_from_h(self.encode(x), w_prev)

    def _pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(h.dtype).unsqueeze(-1)
        cnt = m.sum(dim=-2, keepdim=True).clamp(min=1.0)
        mean = (h * m).sum(dim=-2, keepdim=True) / cnt
        var = (((h - mean) ** 2) * m).sum(dim=-2, keepdim=True) / cnt
        return torch.cat([mean.squeeze(-2), torch.sqrt(var.squeeze(-2) + 1e-6)], dim=-1)

    def value(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.critic(self._pool(self.encode(x), mask)).squeeze(-1)

    def scores_value(self, x: torch.Tensor, w_prev: torch.Tensor, mask: torch.Tensor):
        h = self.encode(x)
        return self._score_from_h(h, w_prev), self.critic(self._pool(h, mask)).squeeze(-1)

    def to_weights(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return scores_to_weights(z, mask)

    @torch.no_grad()
    def act(self, x: torch.Tensor, w_prev: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.to_weights(self.scores(x, w_prev), mask)
