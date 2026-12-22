"""Tests reproductibilite, protocole walk-forward et absence de look-ahead A3."""
from __future__ import annotations

import numpy as np
import torch

from approaches.a3_trend.src.features import build_features
from approaches.a3_trend.src.train import HP, predict_fold, train_fold
from approaches.a3_trend.src.walkforward import oos_mask
from .test_features import synthetic_panel

CPU = torch.device("cpu")


def test_training_reproducible_with_seed():
    feats = build_features(synthetic_panel(n_dates=130, n_symbols=8, seed=5))
    hp = HP(hidden=8, epochs=3, seed=7, dropout=0.1)
    m1, h1 = train_fold(feats, 59, 129, hp, seed=7, device=CPU)
    p1 = predict_fold(m1, feats, 100, 110, CPU)
    m2, h2 = train_fold(feats, 59, 129, hp, seed=7, device=CPU)
    p2 = predict_fold(m2, feats, 100, 110, CPU)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose([x[0] for x in h1], [x[0] for x in h2], atol=1e-7)
    # un autre seed donne d'autres poids
    m3, _ = train_fold(feats, 59, 129, hp, seed=8, device=CPU)
    p3 = predict_fold(m3, feats, 100, 110, CPU)
    assert not np.allclose(p1, p3)


def test_no_lookahead_shift_features_changes_weights():
    """Decaler les features d'une barre change les poids produits par le modele."""
    feats = build_features(synthetic_panel(n_dates=140, n_symbols=8, seed=11))
    torch.manual_seed(0)
    from approaches.a3_trend.src.model import DeepMomentumNet
    model = DeepMomentumNet(n_features=5, hidden=16, dropout=0.0)
    model.eval()
    w_now = predict_fold(model, feats, 100, 115, CPU)

    shifted = build_features(synthetic_panel(n_dates=140, n_symbols=8, seed=11))
    Xs = shifted.X.copy()
    Xs[1:] = shifted.X[:-1]
    Xs[0] = 0.0
    shifted.X = Xs
    w_shift = predict_fold(model, shifted, 100, 115, CPU)
    assert w_now.shape == w_shift.shape == (15, 8)
    assert float(np.abs(w_now - w_shift).max()) > 1e-4
    # chaque ligne de poids reste normalisee |w|_1 = 1
    np.testing.assert_allclose(np.abs(w_now).sum(axis=1), np.ones(15), atol=1e-5)
    np.testing.assert_allclose(np.abs(w_shift).sum(axis=1), np.ones(15), atol=1e-5)


def test_predictions_at_t_ignore_future_prices():
    """Modifier les donnees apres la date t ne change pas les poids a la date t."""
    panel1 = synthetic_panel(n_dates=140, n_symbols=8, seed=13)
    panel2 = panel1.copy()
    cut = panel1["ts"].iloc[0] + __import__("pandas").Timedelta(days=120)
    fut = panel1["ts"] > cut
    panel2.loc[fut, "close"] = panel2.loc[fut, "close"] * 5.0
    panel2.loc[fut, "quote_volume"] = panel2.loc[fut, "quote_volume"] * 2.0
    panel2.loc[fut, "taker_buy_base"] = panel2.loc[fut, "taker_buy_base"] * 0.5
    panel2.loc[fut, "funding"] = -panel2.loc[fut, "funding"]
    f1 = build_features(panel1)
    f2 = build_features(panel2)
    torch.manual_seed(1)
    from approaches.a3_trend.src.model import DeepMomentumNet
    model = DeepMomentumNet(n_features=5, hidden=16, dropout=0.0)
    model.eval()
    idx_cut = int(np.flatnonzero(f1.dates <= cut)[-1])
    w1 = predict_fold(model, f1, idx_cut, idx_cut + 1, CPU)
    w2 = predict_fold(model, f2, idx_cut, idx_cut + 1, CPU)
    np.testing.assert_allclose(w1, w2, atol=1e-6)


def test_oos_mask_protocol():
    m = oos_mask(2662 - 204)  # dev ~2458 dates
    # premier test = 365 + 7 = 372 ; union contigue jusqu'a la fin
    assert not m[:372].any()
    assert m[372:].all()
    n_oos = int(oos_mask(2458).sum())
    assert n_oos == 2458 - 372
