"""Tests trading A5 : poids dollar-neutres, IC, walk-forward sans fuite, backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a5_monde.src import data as D
from approaches.a5_monde.src.features import daily_ic
from approaches.a5_monde.src.trading import (evaluate_weights, fit_model, oos_mask,
                                             predict_df, scores_to_weights, walk_forward)
from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest


def test_scores_to_weights_dollar_neutral_gross_one_and_nan_handling():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=10, freq="D", tz="UTC")
    sc = pd.DataFrame(rng.normal(size=(10, 8)), index=idx, columns=list("ABCDEFGH"))
    sc.iloc[0, 0] = np.nan
    w = scores_to_weights(sc)
    assert np.allclose(w.sum(axis=1), 0.0, atol=1e-9)
    assert np.allclose(w.abs().sum(axis=1), 1.0, atol=1e-9)
    assert w.iloc[0, 0] == 0.0
    # scores constants -> aucun poids
    const = pd.DataFrame(1.0, index=idx, columns=sc.columns)
    assert np.allclose(scores_to_weights(const).to_numpy(), 0.0)


def test_daily_ic_perfect_and_reversed():
    dates = pd.date_range("2023-01-01", periods=5, freq="D", tz="UTC")
    rows = []
    for d in dates:
        y = np.array([0.1, 0.2, -0.1, 0.05, -0.2])
        for j, v in enumerate(y):
            rows.append({"date": d, "symbol": f"S{j}", "fwd_ret": v, "score": v})
    df = pd.DataFrame(rows)
    ic = daily_ic(df)
    assert abs(ic["ic_mean"] - 1.0) < 1e-9
    df["score"] = -df["score"]
    assert abs(daily_ic(df)["ic_mean"] + 1.0) < 1e-9


def _panel(n_days: int = 470, n_syms: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-09-08", periods=n_days, freq="D", tz="UTC")
    mkt = 0.0005 + rng.normal(0, 0.02, size=n_days)
    rets = mkt[:, None] + rng.normal(0, 0.03, size=(n_days, n_syms))
    close = 100 * np.exp(np.cumsum(rets, axis=0))
    syms = [f"S{j:02d}USDT" for j in range(n_syms)]
    frames = []
    for j, s in enumerate(syms):
        frames.append(pd.DataFrame({
            "ts": dates, "symbol": s, "close": close[:, j],
            "quote_volume": rng.uniform(1e6, 1e8, size=n_days),
            "funding": rng.normal(0, 1e-4, size=n_days),
        }))
    panel = pd.concat(frames, ignore_index=True)
    return panel


def test_walk_forward_weights_only_in_test_windows():
    panel = _panel()
    closes = D.pivot(panel, "close")
    rets = D.returns_wide(closes)
    elig = D.eligibility(panel).reindex(index=rets.index, columns=closes.columns).fillna(False)
    weights, folds = walk_forward(rets.index, closes.columns, rets, elig, seed=0)
    dates = rets.index
    mask = oos_mask(len(dates))
    assert mask.sum() > 0
    # aucun poids sur les dates hors OOS (train + embargo)
    assert np.allclose(weights.to_numpy()[~mask], 0.0)
    active = weights.loc[mask]
    nz = active.abs().sum(axis=1) > 0
    assert nz.mean() > 0.5
    assert np.allclose(active[nz].sum(axis=1), 0.0, atol=1e-8)
    assert np.allclose(active[nz].abs().sum(axis=1), 1.0, atol=1e-6)
    # backtest complet + evaluation OOS
    funding_w = D.pivot(panel, "funding").reindex(columns=closes.columns)
    m = evaluate_weights(weights, closes, funding_w, mask, n_trials=3,
                         cost=CostModel(taker_bps=5.0, slippage_bps=1.0))
    assert m["n_periods"] == int(mask.sum())
    assert np.isfinite(m["sharpe"]) and np.isfinite(m["max_drawdown"])
    assert m["turnover"] >= 0.0


def test_walk_forward_score_smoothing_is_causal_and_reduces_turnover():
    panel = _panel()
    closes = D.pivot(panel, "close")
    rets = D.returns_wide(closes)
    elig = D.eligibility(panel).reindex(index=rets.index, columns=closes.columns).fillna(False)
    w1, _ = walk_forward(rets.index, closes.columns, rets, elig, seed=0, score_smooth=1)
    w5, _ = walk_forward(rets.index, closes.columns, rets, elig, seed=0, score_smooth=5)
    mask = oos_mask(len(rets.index))
    turn1 = w1.loc[mask].diff().abs().sum(axis=1).iloc[1:].mean()
    turn5 = w5.loc[mask].diff().abs().sum(axis=1).iloc[1:].mean()
    assert turn5 < turn1
    assert np.allclose(w5.to_numpy()[~mask], 0.0)
    # causalite : modifier les rendements apres la premiere fenetre test <= 462 ne
    # change pas les poids lisses de cette fenetre
    first_test = rets.index[372:462]
    rets2 = rets.copy()
    rets2.loc[rets2.index >= rets.index[462]] *= -2.0
    w5b, _ = walk_forward(rets2.index, closes.columns, rets2, elig, seed=0, score_smooth=5)
    pd.testing.assert_frame_equal(w5.loc[first_test], w5b.loc[first_test])


def test_walk_forward_no_lookahead_when_tampering_future_returns():
    panel = _panel()
    closes = D.pivot(panel, "close")
    rets = D.returns_wide(closes)
    elig = D.eligibility(panel).reindex(index=rets.index, columns=closes.columns).fillna(False)
    w1, folds = walk_forward(rets.index, closes.columns, rets, elig, seed=0)
    # premiere fenetre test : dates[372:462]. Toute modification posterieure a 462
    # ne doit pas changer les poids de cette premiere fenetre.
    first_test = rets.index[372:462]
    rets2 = rets.copy()
    cut = rets.index[462]
    rets2.loc[rets2.index >= cut] = -rets2.loc[rets2.index >= cut] * 2.5
    w2, _ = walk_forward(rets2.index, closes.columns, rets2, elig, seed=0)
    pd.testing.assert_frame_equal(w1.loc[first_test], w2.loc[first_test])
