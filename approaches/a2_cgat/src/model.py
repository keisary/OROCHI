"""A2 CGAT — Graph Attention Network biparti devises ↔ instruments, têtes multi-horizons L1/L3/L5."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GATLayer(nn.Module):
    """Couche GAT dense (attention sur les arêtes de l'adjacence fournie)."""

    def __init__(self, d_in: int, d_out: int, heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.d_out = d_out
        self.W = nn.Linear(d_in, heads * d_out, bias=False)
        self.a = nn.Parameter(torch.empty(heads, 2 * d_out))
        nn.init.xavier_uniform_(self.a)
        self.proj = nn.Linear(heads * d_out, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h : (B, N, d_in) ; adj : (N, N) bool (adj[i, j] = arête source i -> cible j)
        B, N, _ = h.shape
        wh = self.W(h).view(B, N, self.heads, self.d_out)
        s = (wh * self.a[:, : self.d_out]).sum(-1)  # (B, N, H)
        t = (wh * self.a[:, self.d_out :]).sum(-1)  # (B, N, H)
        e = F.leaky_relu(s[:, :, None, :] + t[:, None, :, :], 0.2)  # (B, i, j, H)
        e = e.masked_fill(~adj[None, :, :, None], float("-inf"))
        alpha = self.drop(torch.softmax(e, dim=1))  # softmax sur les sources i
        out = torch.einsum("bijh,bihd->bjhd", alpha, wh).reshape(B, N, self.heads * self.d_out)
        out = self.proj(out)
        return self.norm(h + out)


class CGAT(nn.Module):
    """Currency Graph Attention Network.

    x : (B, S, F) features des instruments → projection par nœud → nœuds devises =
    embeddings appris → L couches GAT sur le graphe biparti → têtes multi-horizons sur les
    instruments : L1 (H), L3 (H × 3 logits), L5 (H).
    """

    def __init__(
        self,
        n_feat: int,
        n_inst: int,
        n_nodes: int,
        horizons: tuple[int, ...],
        d: int = 32,
        heads: int = 2,
        layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizons = tuple(horizons)
        H = len(self.horizons)
        self.n_inst = n_inst
        self.inst_proj = nn.Linear(n_feat, d)
        self.curr_emb = nn.Parameter(torch.zeros(n_nodes - n_inst, d))
        nn.init.normal_(self.curr_emb, std=0.02)
        self.layers = nn.ModuleList([GATLayer(d, d, heads, dropout) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head_l1 = nn.Linear(d, H)
        self.head_l3 = nn.Linear(d, 3 * H)
        self.head_l5 = nn.Linear(d, H)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> dict[str, torch.Tensor]:
        B, S, _ = x.shape
        h = torch.cat([self.inst_proj(x), self.curr_emb.unsqueeze(0).expand(B, -1, -1)], dim=1)
        h = self.drop(h)
        for layer in self.layers:
            h = layer(h, adj)
        hi = h[:, :S]
        l1 = self.head_l1(hi)
        l3 = self.head_l3(hi).view(B, S, len(self.horizons), 3)
        l5 = self.head_l5(hi)
        return {"l1": l1, "l3": l3, "l5": l5}
