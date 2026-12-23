"""Politique acteur-critique PPO A6 (sortie tanh -> poids |w|=1, dollar-neutres).

Architecture :
- encodeur par actif partage entre les symboles : x_t (F features) -> H (-> H) ;
- score_i = tete_acteur(h_i) + alpha * w_prev_i  (alpha = priori de persistance,
  initialise a 2.0 : le cout de turnover pousse l'agent a ne pas tout retourner) ;
- action z ~ N(score, sigma^2) (sigma scalaire appris, log_std) ;
- poids : a = tanh(z) * mask ; centre sur les actifs eligibles (dollar-neutre) ;
  normalise somme |w| = 1 ; 0 hors univers.
- critique : pooling (moyenne, ecart-type) des embeddings des actifs eligibles -> V(s).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .data import N_FEATURES


def scores_to_weights(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """tanh + centrage dollar-neutre + normalisation |w|=1 sur les actifs eligibles.

    scores, mask : [..., N] (mask 0/1 ou bool). Retourne w [..., N].
    """
    m = mask.to(scores.dtype)
    a = torch.tanh(scores) * m
    cnt = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    b = (a - a.sum(dim=-1, keepdim=True) / cnt) * m
    den = b.abs().sum(dim=-1, keepdim=True)
    return torch.where(den > 1e-8, b / den.clamp(min=1e-8), torch.zeros_like(b))


def gaussian_logp(z: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
    """Log-probabilite gaussienne sommee sur les actifs eligibles. Retourne [...,]."""
    std = log_std.exp()
    lp = -0.5 * ((z - mean) / std) ** 2 - log_std - 0.5 * math.log(2.0 * math.pi)
    return (lp * mask.to(lp.dtype)).sum(dim=-1)


class ActorCritic(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, hidden: int = 24,
                 n_hidden_layers: int = 1, linear_actor: bool = False,
                 init_log_std: float = -1.2, init_alpha: float = 2.0,
                 head_init_std: float = 0.05, prior_scale: float = 0.0,
                 prior_idx: int = -1, prior_blend: float = 0.0):
        super().__init__()
        self.n_features = int(n_features)
        self.hidden = int(hidden)
        self.linear_actor = bool(linear_actor)
        self.prior_scale = float(prior_scale)
        self.prior_idx = int(prior_idx)
        self.prior_blend = float(prior_blend)
        layers: list[nn.Module] = [nn.Linear(self.n_features, self.hidden), nn.Tanh()]
        for _ in range(int(n_hidden_layers) - 1):
            layers += [nn.Linear(self.hidden, self.hidden), nn.Tanh()]
        self.encoder = nn.Sequential(*layers)
        self.actor_head = nn.Linear(self.hidden, 1)
        if self.linear_actor:
            self.lin = nn.Linear(self.n_features, 1, bias=False)
            nn.init.zeros_(self.lin.weight)
        self.critic = nn.Sequential(
            nn.Linear(2 * self.hidden, self.hidden),
            nn.Tanh(),
            nn.Linear(self.hidden, 1),
        )
        self.log_std = nn.Parameter(torch.tensor(float(init_log_std)))
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.normal_(self.actor_head.weight, std=float(head_init_std))
        nn.init.zeros_(self.actor_head.bias)
        if self.linear_actor:
            nn.init.zeros_(self.lin.weight)

    # --- forward ---------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x [..., N, F] -> h [..., N, H]."""
        lead = x.shape[:-2]
        n = x.shape[-2]
        h = self.encoder(x.reshape(-1, x.shape[-1]))
        return h.reshape(*lead, n, self.hidden)

    def _pool_value(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(h.dtype).unsqueeze(-1)
        cnt = m.sum(dim=-2, keepdim=True).clamp(min=1.0)
        mean = (h * m).sum(dim=-2, keepdim=True) / cnt
        var = (((h - mean) ** 2) * m).sum(dim=-2, keepdim=True) / cnt
        pooled = torch.cat([mean.squeeze(-2), torch.sqrt(var.squeeze(-2) + 1e-6)], dim=-1)
        return self.critic(pooled).squeeze(-1)

    def _score_from_h(self, x: torch.Tensor, h: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
        s = self.actor_head(h).squeeze(-1)
        if self.linear_actor:
            s = s + self.lin(x).squeeze(-1)
        if self.prior_scale != 0.0 and self.prior_idx >= 0:
            s = s + self.prior_scale * x[..., self.prior_idx]
        return s + self.alpha * w_prev

    def scores(self, x: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
        """x [..., N, F], w_prev [..., N] -> scores [..., N]."""
        h = self.encode(x)
        return self._score_from_h(x, h, w_prev)

    def scores_value(self, x: torch.Tensor, w_prev: torch.Tensor, mask: torch.Tensor):
        """x [..., N, F], w_prev [..., N] -> (scores [..., N], V [...])."""
        h = self.encode(x)
        scores = self._score_from_h(x, h, w_prev)
        return scores, self._pool_value(h, mask)

    def value(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [..., N, F], mask [..., N] -> V [...,]."""
        return self._pool_value(self.encode(x), mask)

    # --- actions ---------------------------------------------------------
    def _prior_w(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Portefeuille prior : feature x[..., prior_idx] centree, |w|1 = 1, dollar-neutre."""
        m = mask.to(x.dtype)
        s = x[..., self.prior_idx] * m
        cnt = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
        s = (s - s.sum(dim=-1, keepdim=True) / cnt) * m
        den = s.abs().sum(dim=-1, keepdim=True)
        return torch.where(den > 1e-8, s / den.clamp(min=1e-8), torch.zeros_like(s))

    def to_weights(self, z: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Poids executes : (1-blend) * poids PPO(z) + blend * poids prior."""
        w = scores_to_weights(z, mask)
        if self.prior_blend > 0.0 and self.prior_idx >= 0:
            w = (1.0 - self.prior_blend) * w + self.prior_blend * self._prior_w(x, mask)
        return w

    def sample(self, x: torch.Tensor, w_prev: torch.Tensor, mask: torch.Tensor,
               generator: torch.Generator | None = None):
        """Echantillonne z ~ N(scores, sigma^2), retourne (z, w, logp)."""
        mean = self.scores(x, w_prev)
        std = self.log_std.exp()
        eps = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
        z = mean + std * eps
        logp = gaussian_logp(z, mean, self.log_std, mask)
        w = self.to_weights(z, x, mask)
        return z, w, logp

    @torch.no_grad()
    def act(self, x: torch.Tensor, w_prev: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Action deterministe (moyenne) : poids cibles [..., N]."""
        return self.to_weights(self.scores(x, w_prev), x, mask)
