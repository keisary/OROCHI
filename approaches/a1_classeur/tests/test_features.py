"""Tests des features A1 : causalite, pas de NaN futurs trompeurs, no-lookahead."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a1_classeur.src.features import (build_features, cross_sectional_rank,
                                                  forward_returns, pivot, stack_features)
from approaches.a1_classeur.src.model import lgbm_fit_predict
from approaches.a1_classeur.src.portfolio import decile_weights, eligibility


def test_features_ignore_future_bars(panel):
    """Perturber strictement les barres futures ne change AUCUNE feature <= t."""
    dates = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    cut = dates[200]
    feats_base = build_features(panel)

    p2 = panel.copy()
    fut = p2["ts"] > cut
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "trades",
              "taker_buy_base", "taker_buy_quote"]:
        p2.loc[fut, c] = p2.loc[fut, c] * 1.73 + 5.0
    p2.loc[fut, "funding"] = p2.loc[fut, "funding"] + 0.002
    feats_pert = build_features(p2)

    for name, base in feats_base.items():
        a = base.loc[base.index <= cut]
        b = feats_pert[name].loc[feats_pert[name].index <= cut]
        pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-12, rtol=1e-12,
                                      obj=f"feature {name} modifiee par le futur")


def test_features_have_history_before_use(panel):
    """Les features longues (ret_90, vol_30, fund_mean_30, beta_btc) sont NaN au debut."""
    feats = build_features(panel)
    dates = feats["ret_90"].index
    assert feats["ret_90"].iloc[:90].isna().all().all()
    assert feats["vol_30"].iloc[:30].isna().all().all()
    assert feats["fund_mean_30"].iloc[:29].isna().all().all()
    assert feats["fund_mean_7"].iloc[:6].isna().all().all()
    assert feats["beta_btc"].iloc[:20].isna().all().all()
    # puis remplies et finies
    tail = feats["ret_90"].iloc[-50:]
    assert tail.notna().all().all() and np.isfinite(tail.to_numpy()).all()


def test_shift_features_one_bar_changes_scores_and_weights(panel):
    """No-lookahead : decaler les features d'1 bar change la prediction ET les poids."""
    feats = build_features(panel)
    elig = eligibility(panel, top=50, min_history=30)
    closes = pivot(panel, "close")
    dates = pd.DatetimeIndex(closes.index)

    X = stack_features(feats, mask=elig)
    X_shift = stack_features({k: v.shift(1) for k, v in feats.items()}, mask=elig)
    y = cross_sectional_rank(forward_returns(closes, 1), elig).stack().reindex(X.index)

    X = X.reindex(index=X_shift.index)
    pos = pd.Series(np.arange(len(dates)), index=dates).reindex(X.index.get_level_values(0)).to_numpy()
    tr = (pos < 250) & np.isfinite(y.reindex(X.index).to_numpy())
    te = (pos >= 280) & (pos < 320)
    yv = y.reindex(X.index).to_numpy(dtype=float)
    assert tr.sum() > 500 and te.sum() > 50

    p1 = lgbm_fit_predict(X.loc[tr], yv[tr], X.loc[te], params={"n_estimators": 60, "verbose": -1})
    p2 = lgbm_fit_predict(X_shift.loc[tr], yv[tr], X_shift.loc[te], params={"n_estimators": 60, "verbose": -1})
    assert not np.allclose(p1, p2), "decaler les features d'1 bar ne change pas la prediction"

    idx = X.index[te]
    s1 = pd.Series(p1, index=idx).unstack("symbol")
    s2 = pd.Series(p2, index=idx).unstack("symbol")
    w1 = decile_weights(s1, elig)
    w2 = decile_weights(s2, elig)
    assert (w1 - w2).abs().sum().sum() > 0, "decaler les features d'1 bar ne change pas les poids"


def test_feature_stack_contains_no_label_column(panel):
    """Les features ne contiennent jamais de rendement futur."""
    feats = build_features(panel)
    assert set(feats) == {
        "ret_1", "ret_3", "ret_7", "ret_14", "ret_30", "ret_60", "ret_90",
        "vol_7", "vol_30", "range", "log_qv", "qv_z30", "taker_buy_ratio", "log_trades",
        "fund_mean_7", "fund_mean_30", "fund_z_7", "fund_prev", "age", "beta_btc",
    }
    assert not any("fwd" in k for k in feats)
