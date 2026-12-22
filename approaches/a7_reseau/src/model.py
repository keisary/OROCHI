"""GCN maison en torch (sans torch_geometric) + contrôle MLP apparié — A7."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GCN(nn.Module):
    """GCN à ``layers`` couches : H <- sigma(Â H W) ; tête linéaire -> score par nœud.

    Pour layers=2 : H1 = relu(Â X W1), H2 = Â H1 W2, score = H2 w3.
    """

    def __init__(self, in_dim: int = 6, hidden: int = 32, layers: int = 2,
                 dropout: float = 0.0):
        super().__init__()
        if int(layers) < 1:
            raise ValueError("layers must be >= 1")
        self.layers = nn.ModuleList()
        d = int(in_dim)
        for _ in range(int(layers)):
            self.layers.append(nn.Linear(d, int(hidden)))
            d = int(hidden)
        self.head = nn.Linear(d, 1)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (..., N, F) ; adj: (..., N, N) = Â
        h = x
        for lin in self.layers:
            h = F.relu(lin(torch.matmul(adj, h)))
            if self.dropout > 0.0:
                h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h).squeeze(-1)


class MLP(nn.Module):
    """Contrôle sans graphe : même profondeur, même largeur, aucun message passing."""

    def __init__(self, in_dim: int = 6, hidden: int = 32, layers: int = 2,
                 dropout: float = 0.0):
        super().__init__()
        if int(layers) < 1:
            raise ValueError("layers must be >= 1")
        self.layers = nn.ModuleList()
        d = int(in_dim)
        for _ in range(int(layers)):
            self.layers.append(nn.Linear(d, int(hidden)))
            d = int(hidden)
        self.head = nn.Linear(d, 1)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        h = x
        for lin in self.layers:
            h = F.relu(lin(h))
            if self.dropout > 0.0:
                h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h).squeeze(-1)


def make_model(kind: str, in_dim: int = 6, hidden: int = 32, layers: int = 2,
               dropout: float = 0.0) -> nn.Module:
    kind = str(kind).lower()
    if kind == "gcn":
        return GCN(in_dim=in_dim, hidden=hidden, layers=layers, dropout=dropout)
    if kind == "mlp":
        return MLP(in_dim=in_dim, hidden=hidden, layers=layers, dropout=dropout)
    raise ValueError(f"unknown model kind: {kind!r}")


def fit_predict(kind: str, x_tr: torch.Tensor, a_tr: torch.Tensor, m_tr: torch.Tensor,
                y_tr: torch.Tensor, x_te: torch.Tensor, a_te: torch.Tensor,
                *, hidden: int = 32, layers: int = 2, epochs: int = 30, lr: float = 1e-3,
                weight_decay: float = 1e-3, batch_size: int = 64, dropout: float = 0.0,
                seed: int = 42, device: str = "cpu") -> np.ndarray:
    """Entraîne par mini-batches de graphes (date = un graphe) et prédit sur x_te.

    Perte = MSE masquée sur les nœuds dont la cible est valide (``m_tr`` = ymask).
    ``a_tr``/``a_te`` ne sont utilisés que par le GCN (ignorés par le MLP).
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = make_model(kind, in_dim=int(x_tr.shape[-1]), hidden=hidden, layers=layers,
                       dropout=dropout).to(device)
    n = int(x_tr.shape[0])
    if n == 0:
        return np.zeros((int(x_te.shape[0]), int(x_te.shape[1])), dtype=np.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    rng = np.random.default_rng(int(seed))
    model.train()
    for _ in range(int(epochs)):
        order = rng.permutation(n)
        for start in range(0, n, int(batch_size)):
            idx = torch.as_tensor(order[start:start + int(batch_size)], device=device)
            xb = x_tr[idx]
            ab = a_tr[idx] if kind == "gcn" else None
            yb = y_tr[idx]
            mb = m_tr[idx].to(torch.float32)
            pred = model(xb, ab)
            loss = ((pred - yb) ** 2 * mb).sum() / mb.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred_te = model(x_te, a_te if kind == "gcn" else None)
    return pred_te.detach().cpu().numpy().astype(np.float32)
