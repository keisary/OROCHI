"""A1 MHTN — réseau : TCN causal (convolutions dilatées) + têtes multi-horizons L1 / L3 / L5."""

from __future__ import annotations

import torch
from torch import nn


class TCNBlock(nn.Module):
    """Bloc résiduel TCN causal : conv dilatée (pad à gauche seulement) → BN → ReLU → dropout."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)
        self.bn = nn.BatchNorm1d(c_out)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        y = nn.functional.pad(x, (self.pad, 0))
        y = self.conv(y)[..., : x.shape[-1]]
        y = self.drop(self.act(self.bn(y)))
        return y + self.skip(x)


class MHTN(nn.Module):
    """Multi-Horizon Temporal Network.

    x : (B, T, F) → TCN causal → représentations à la dernière barre t → pour chaque horizon h :
    L1 (1), L3 (3 logits), L5 (1).
    """

    def __init__(
        self,
        n_feat: int,
        horizons: tuple[int, ...],
        channels: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4),
        kernel: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizons = tuple(horizons)
        blocks = []
        c = n_feat
        for d in dilations:
            blocks.append(TCNBlock(c, channels, kernel, d, dropout))
            c = channels
        self.tcn = nn.Sequential(*blocks)
        self.head_l1 = nn.ModuleDict({str(h): nn.Linear(channels, 1) for h in self.horizons})
        self.head_l3 = nn.ModuleDict({str(h): nn.Linear(channels, 3) for h in self.horizons})
        self.head_l5 = nn.ModuleDict({str(h): nn.Linear(channels, 1) for h in self.horizons})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.tcn(x.transpose(1, 2))[..., -1]  # (B, C)
        l1 = torch.cat([self.head_l1[str(k)](h) for k in self.horizons], dim=1)
        l3 = torch.stack([self.head_l3[str(k)](h) for k in self.horizons], dim=1)
        l5 = torch.cat([self.head_l5[str(k)](h) for k in self.horizons], dim=1)
        return {"l1": l1, "l3": l3, "l5": l5}
