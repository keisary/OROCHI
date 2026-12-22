"""Tests « pas de look-ahead » : décaler les features d'1 bar change prédiction et poids."""
from __future__ import annotations

import numpy as np
import torch

from approaches.a7_reseau.src.graph import adjacency_tensor
from approaches.a7_reseau.src.model import GCN
from approaches.a7_reseau.src.panel import build_dataset
from approaches.a7_reseau.src.pipeline import scores_to_weights
from approaches.a7_reseau.tests.helpers import make_synthetic_panel


def _small_dataset():
    panel, dates = make_synthetic_panel(n_days=130, n_symbols=12, seed=8)
    data = build_dataset(panel, dates, top=6, min_history=30, max_nodes=6,
                         corr_window=10, corr_min_periods=5)
    adj = adjacency_tensor(data["C"], data["mask"], k=3)
    return data, dates, adj


def test_shifting_features_by_one_bar_changes_predictions_and_weights():
    data, dates, adj = _small_dataset()
    torch.manual_seed(0)
    model = GCN(in_dim=data["X"].shape[-1], hidden=16, layers=2).eval()
    x = torch.as_tensor(data["X"])
    a = torch.as_tensor(adj)
    with torch.no_grad():
        pred = model(x, a).numpy()
        # features décalées d'une barre : X_lag[t] = X[t-1]
        x_lag = np.zeros_like(data["X"])
        x_lag[1:] = data["X"][:-1]
        pred_lag = model(torch.as_tensor(x_lag), a).numpy()
    assert not np.allclose(pred, pred_lag), "la prédiction doit dépendre des features du jour"
    w = scores_to_weights(pred, data["sym_idx"], data["n_nodes"], dates, data["symbols"])
    w_lag = scores_to_weights(pred_lag, data["sym_idx"], data["n_nodes"], dates, data["symbols"])
    assert not np.allclose(w.to_numpy(), w_lag.to_numpy()), "les poids doivent changer"
    diff = np.abs(w.to_numpy() - w_lag.to_numpy()).sum(axis=1)
    assert diff[40:].mean() > 1e-4


def test_features_at_t_do_not_change_when_future_panel_is_replaced():
    panel, dates = make_synthetic_panel(n_days=130, n_symbols=12, seed=9)
    data = build_dataset(panel, dates, top=6, min_history=30, max_nodes=6,
                         corr_window=10, corr_min_periods=5)
    t0 = 100
    rng = np.random.default_rng(7)
    pert = panel.copy()
    future = pert["ts"] > dates[t0]
    pert.loc[future, "close"] = pert.loc[future, "close"].to_numpy() * rng.uniform(
        0.2, 3.0, size=int(future.sum()))
    pert.loc[future, "quote_volume"] = rng.lognormal(15, 2, size=int(future.sum()))
    alt = build_dataset(pert, dates, top=6, min_history=30, max_nodes=6,
                        corr_window=10, corr_min_periods=5)
    assert np.allclose(data["X"][:t0 + 1], alt["X"][:t0 + 1])
    assert np.allclose(data["C"][:t0 + 1], alt["C"][:t0 + 1])
    # même modèle, même date : prédiction identique malgré le futur modifié
    adj_a = adjacency_tensor(data["C"], data["mask"], k=3)
    adj_b = adjacency_tensor(alt["C"], alt["mask"], k=3)
    torch.manual_seed(1)
    model = GCN(in_dim=6, hidden=8, layers=2).eval()
    with torch.no_grad():
        pa = model(torch.as_tensor(data["X"][:t0 + 1]), torch.as_tensor(adj_a[:t0 + 1]))
        pb = model(torch.as_tensor(alt["X"][:t0 + 1]), torch.as_tensor(adj_b[:t0 + 1]))
    assert torch.allclose(pa, pb, atol=1e-6)
