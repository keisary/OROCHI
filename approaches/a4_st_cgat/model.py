"""A4 ST-CGAT — modèle : TCN causal par instrument → FiLM régime → CGAT biparti → score scalaire."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from approaches.a2_cgat.src.model import GATLayer


class CausalConvBlock(nn.Module):
    def __init__(self, c: int, k: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.k = k
        self.dilation = dilation
        self.conv = nn.Conv1d(c, c, k, dilation=dilation)
        self.bn = nn.BatchNorm1d(c)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        y = F.pad(x, ((self.k - 1) * self.dilation, 0))
        y = self.conv(y)[..., : x.shape[-1]]
        return x + self.drop(self.act(self.bn(y)))


class STCGAT(nn.Module):
    """x (B, N, T, F), r (B, R) régime non centré, adj (n_nodes, n_nodes) bool → scores (B, N)."""

    def __init__(
        self,
        n_feat: int,
        n_reg: int,
        n_inst: int = 25,
        n_nodes: int = 36,
        d: int = 32,
        heads: int = 2,
        layers: int = 2,
        k: int = 3,
        dropout: float = 0.1,
        use_film: bool = True,
        factor: bool = False,
        base_idx=None,
        quote_idx=None,
    ):
        super().__init__()
        self.n_inst = n_inst
        self.d = d
        self.factor = factor
        if factor:
            self.register_buffer("base_idx", torch.as_tensor(base_idx, dtype=torch.long))
            self.register_buffer("quote_idx", torch.as_tensor(quote_idx, dtype=torch.long))
        self.in_proj = nn.Linear(n_feat, d)
        self.conv1 = CausalConvBlock(d, k, 1, dropout)
        self.conv2 = CausalConvBlock(d, k, 2, dropout)
        self.use_film = use_film
        if use_film:
            self.film = nn.Sequential(nn.Linear(n_reg, d), nn.SiLU(), nn.Linear(d, 2 * d))
        else:
            self.film = None
        self.curr_emb = nn.Parameter(torch.zeros(n_nodes - n_inst, d))
        nn.init.normal_(self.curr_emb, std=0.02)
        self.layers = nn.ModuleList([GATLayer(d, d, heads, dropout) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor, r: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, N, T, _F = x.shape
        h = self.in_proj(x)  # (B,N,T,d)
        h = h.reshape(B * N, T, self.d).transpose(1, 2)  # (B*N, d, T)
        h = self.conv2(self.conv1(h))[..., -1].view(B, N, self.d)
        if self.film is not None:
            gb = self.film(r)  # (B, 2d)
            g, b = gb[:, : self.d], gb[:, self.d :]
            h = h * (1.0 + g[:, None, :]) + b[:, None, :]
        nodes = torch.cat([h, self.curr_emb.unsqueeze(0).expand(B, -1, -1)], dim=1)
        nodes = self.drop(nodes)
        for layer in self.layers:
            nodes = layer(nodes, adj)
        if self.factor:
            f = self.head(nodes[:, self.n_inst :]).squeeze(-1)  # (B, n_curr) forces devises
            return f[:, self.base_idx] - f[:, self.quote_idx]
        return self.head(nodes[:, :N]).squeeze(-1)
