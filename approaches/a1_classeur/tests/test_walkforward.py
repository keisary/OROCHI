"""Tests walk-forward purges et de bout en bout sur donnees synthetiques."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a1_classeur.src.features import (build_features, cross_sectional_rank,
                                                  forward_returns, pivot, stack_features)
from approaches.a1_classeur.src.model import walkforward_scores
from approaches.a1_classeur.src.pipeline import check_thresholds, verdict_for
from approaches.a1_classeur.src.portfolio import eligibility, oos_mask


def _const_fit(Xtr, ytr, Xte):
    return np.zeros(len(Xte))


def test_walkforward_scores_only_on_test_windows(panel):
    feats = build_features(panel)
    elig = eligibility(panel, top=50, min_history=30)
    X = stack_features(feats, mask=elig)
    closes = pivot(panel, "close")
    dates = pd.DatetimeIndex(closes.index)
    y = cross_sectional_rank(forward_returns(closes, 1), elig).stack().reindex(X.index)
    scores = walkforward_scores(X, y, dates, fit_predict=_const_fit, train=200, test=60, embargo=7)
    mask = oos_mask(len(dates), train=200, test=60, embargo=7)
    scored = scores.notna().any(axis=1).to_numpy()
    assert scored.any()
    assert (scored <= mask).all(), "un score existe hors fenetre test"
    assert (scores.notna().sum(axis=1)[scored] > 0).all()
    # aucune date de test avant train + embargo
    assert not scored[: 200 + 7].any()


def test_walkforward_fit_never_sees_future_rows(panel):
    """Le fit ne recoit que des lignes de la fenetre train (pas de fuite de dates test)."""
    feats = build_features(panel)
    elig = eligibility(panel, top=50, min_history=30)
    X = stack_features(feats, mask=elig)
    closes = pivot(panel, "close")
    dates = pd.DatetimeIndex(closes.index)
    y = cross_sectional_rank(forward_returns(closes, 7), elig).stack().reindex(X.index)

    seen = []

    def spy(Xtr, ytr, Xte):
        assert len(Xtr) == len(ytr)
        assert ytr.std() > 0  # des labels varies
        seen.append((set(Xtr.index.get_level_values(0)), set(Xte.index.get_level_values(0))))
        return np.zeros(len(Xte))

    walkforward_scores(X, y, dates, fit_predict=spy, train=200, test=60, embargo=7)
    assert seen
    for tr_ts, te_ts in seen:
        assert tr_ts.isdisjoint(te_ts)
        assert max(tr_ts) < min(te_ts)
        gap = (min(te_ts) - max(tr_ts)).days
        assert gap >= 7  # embargo >= horizon du label


def test_thresholds_logic():
    good = {"sharpe": 0.9, "t": 2.5, "dsr": 0.97, "max_drawdown": 0.15,
            "sharpe_x2.0": 0.85}
    assert verdict_for(good) == ("GO", {k: True for k in check_thresholds(good)})
    for key, val in [("sharpe", 0.79), ("t", 1.9), ("dsr", 0.94), ("max_drawdown", 0.25),
                     ("sharpe_x2.0", 0.79)]:
        bad = dict(good)
        bad[key] = val
        v, checks = verdict_for(bad)
        assert v == "NO-GO" and not all(checks.values())
    # egalite a 0.80 ne bat pas tsmom_30
    tie = dict(good, sharpe=0.80)
    assert verdict_for(tie)[0] == "NO-GO"
