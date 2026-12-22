"""Tests du rebalance, des seuils et de l'evaluation OOS (moteur du socle)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a2_porteur.src.evaluate import check_thresholds, evaluate_variant
from approaches.a2_porteur.src.signals import apply_rebalance, strategy_weights
from approaches.a2_porteur.tests.helpers import make_frames


def test_rebalance_holds_weights_between_dates():
    """Frequence k : les poids ne changent qu'aux lignes multiples de k."""
    idx, syms, closes, funding, elig = make_frames(n=30)
    w1 = strategy_weights(funding, closes, elig, window=3, lag=1, rebal=1)
    w2 = strategy_weights(funding, closes, elig, window=3, lag=1, rebal=2)
    w5 = strategy_weights(funding, closes, elig, window=3, lag=1, rebal=5)
    pd.testing.assert_series_equal(w2.iloc[1], w2.iloc[0], check_names=False)
    pd.testing.assert_series_equal(w2.iloc[3], w2.iloc[2], check_names=False)
    pd.testing.assert_series_equal(w2.iloc[2], w1.iloc[2], check_names=False)  # rebalance = signal du jour
    pd.testing.assert_series_equal(w2.iloc[4], w1.iloc[4], check_names=False)
    for j in range(1, 5):
        pd.testing.assert_series_equal(w5.iloc[j], w5.iloc[0], check_names=False)
    pd.testing.assert_series_equal(w5.iloc[5], w1.iloc[5], check_names=False)

    def turn(w):
        return w.diff().abs().sum(axis=1).iloc[6:].mean()

    assert turn(w2) < turn(w1)
    assert turn(w5) < turn(w2)
    # apply_rebalance ne cree aucun NaN et |w| reste <= 1
    r = apply_rebalance(w1, 3)
    assert np.isfinite(r.to_numpy()).all()
    assert (r.abs().to_numpy() <= 1.0).all()


def test_threshold_check_logic():
    """GO seulement si TOUS les seuils passent ; egaler tsmom_30 (S0 dev) ne suffit pas."""
    ok = {"sharpe": 1.2, "t_stat": 3.0, "dsr": 0.99, "max_drawdown": 0.10, "sharpe_x2": 0.9}
    assert check_thresholds(ok)["pass"] is True
    assert check_thresholds({**ok, "sharpe": 0.79})["pass"] is False
    assert check_thresholds({**ok, "t_stat": 1.9})["pass"] is False
    assert check_thresholds({**ok, "dsr": 0.94})["pass"] is False
    assert check_thresholds({**ok, "max_drawdown": 0.25})["pass"] is False
    assert check_thresholds({**ok, "sharpe_x2": 0.79})["pass"] is False
    # Sharpe 0.741 / t 1.77 = tsmom_30 (S0 dev) : il faut faire STRICTEMENT mieux
    assert check_thresholds({**ok, "sharpe": 0.741, "t_stat": 1.77})["pass"] is False
    assert check_thresholds({**ok, "sharpe": 0.80, "t_stat": 2.00})["pass"] is True


def test_evaluate_variant_keys_and_period_count():
    """evaluate_variant renvoie les cles attendues et exactement les periodes OOS."""
    idx, syms, closes, funding, elig = make_frames(n=40)
    w = strategy_weights(funding, closes, elig, window=3, lag=1)
    mask = np.zeros(len(idx), dtype=bool)
    mask[10:] = True
    m = evaluate_variant(w, closes, funding, mask, n_trials=3)
    for key in ("sharpe", "t_stat", "dsr", "max_drawdown", "turnover",
                "sharpe_x2", "sharpe_x1.5", "total_return", "n_periods", "returns"):
        assert key in m
    assert m["n_periods"] == int(mask.sum())
    assert len(m["returns"]) == int(mask.sum())
    assert list(m["returns"].index) == list(closes.index[mask])
    assert np.isfinite([m["sharpe"], m["t_stat"], m["dsr"], m["max_drawdown"]]).all()
