"""Tests du socle OROCHI-FX (phase M4 — porte G4) : coûts, moteur, walk-forward, métriques, registre."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from socle.costs import CostModel, trade_cost
from socle.engine import forward_returns, run_backtest
from socle.metrics import deflated_sharpe_ratio, max_drawdown, sharpe, summarize, t_stat, total_return
from socle.registry import count_trials, load_chain, preregister, verify_chain
from socle.walkforward import purged_folds

TS3 = pd.date_range("2020-01-01", periods=3, freq="h", tz="UTC")


# ------------------------------------------------------------------ coûts
def test_cost_simple():
    dw = pd.DataFrame({"A": [1.0]}, index=TS3[:1])
    sp = pd.DataFrame({"A": [1.0]}, index=TS3[:1])  # 1 bp de spread
    c = trade_cost(dw, sp, CostModel(slippage_bps=0.5, mult=1.0))
    # |Δw| × (0.5×1 + 0.5) = 1.0 bp = 1e-4
    assert c.iloc[0] == pytest.approx(1e-4)


def test_cost_stress_doubles():
    dw = pd.DataFrame({"A": [1.0]}, index=TS3[:1])
    sp = pd.DataFrame({"A": [1.0]}, index=TS3[:1])
    c1 = trade_cost(dw, sp, CostModel(0.5, 1.0))
    c2 = trade_cost(dw, sp, CostModel(0.5, 2.0))
    assert c2.iloc[0] == pytest.approx(2 * c1.iloc[0])
    assert CostModel(0.5, 1.0).stressed(2.0).mult == 2.0


def test_cost_zero_turnover():
    dw = pd.DataFrame(0.0, index=TS3, columns=["A"])
    sp = pd.DataFrame(1.0, index=TS3, columns=["A"])
    c = trade_cost(dw, sp, CostModel())
    assert (c == 0).all()


def test_cost_two_assets():
    dw = pd.DataFrame([[0.5, 0.5]], index=TS3[:1], columns=["A", "B"])
    sp = pd.DataFrame([[0.0, 2.0]], index=TS3[:1], columns=["A", "B"])
    c = trade_cost(dw, sp, CostModel(slippage_bps=0.5))
    # A: 0.5×(0.5×0+0.5)=0.25 bp ; B: 0.5×(0.5×2+0.5)=0.75 bp -> total 1.0 bp = 1e-4
    assert c.iloc[0] == pytest.approx(1e-4)


# ------------------------------------------------------------------ moteur
def _toy():
    closes = pd.DataFrame({"EURUSD": [100.0, 110.0, 121.0]}, index=TS3)
    weights = pd.DataFrame({"EURUSD": [1.0, 1.0, 0.0]}, index=TS3)
    spread = pd.DataFrame({"EURUSD": [2.0, 2.0, 2.0]}, index=TS3)
    return closes, weights, spread


def test_engine_identity_hand():
    closes, weights, spread = _toy()
    res = run_backtest(weights, closes, spread, CostModel(slippage_bps=0.5, mult=1.0))
    # fwd: 0.10, 0.10, 0 ; |dw|: 1, 0, 1 ; coût unitaire 0.5×2+0.5 = 1.5 bp
    assert res.gross.iloc[0] == pytest.approx(0.10)
    assert res.gross.iloc[1] == pytest.approx(0.10)
    assert res.gross.iloc[2] == pytest.approx(0.0)
    assert res.fees.iloc[0] == pytest.approx(1.5e-4)
    assert res.fees.iloc[1] == pytest.approx(0.0)
    assert res.fees.iloc[2] == pytest.approx(1.5e-4)
    assert res.returns.iloc[0] == pytest.approx(0.10 - 1.5e-4)
    assert res.returns.iloc[2] == pytest.approx(-1.5e-4)
    assert res.turnover.iloc[0] == pytest.approx(1.0)
    assert res.turnover.iloc[2] == pytest.approx(1.0)


def test_engine_zero_weights():
    closes, _, spread = _toy()
    w0 = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    res = run_backtest(w0, closes, spread)
    assert (res.returns == 0).all()
    assert (res.turnover == 0).all()


def test_engine_stress_doubles_fees():
    closes, weights, spread = _toy()
    r1 = run_backtest(weights, closes, spread, CostModel(0.5, 1.0))
    r2 = run_backtest(weights, closes, spread, CostModel(0.5, 2.0))
    assert np.allclose(r2.fees.to_numpy(), 2 * r1.fees.to_numpy())
    assert np.allclose(r2.gross.to_numpy(), r1.gross.to_numpy())


def test_engine_missing_bar_no_position():
    closes = pd.DataFrame({"A": [100.0, np.nan, 121.0]}, index=TS3)
    w = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=TS3)
    res = run_backtest(w, closes)
    # pas de position la ou la barre manque ; aucun rendement brut sur des donnees absentes
    assert res.weights["A"].iloc[1] == 0.0
    assert (res.gross == 0).all()
    # turnover : 1 -> 0 -> 1 (le poids revient quand la barre revient)
    assert res.turnover.to_list() == [1.0, 1.0, 1.0]


def test_forward_returns():
    closes, _, _ = _toy()
    f = forward_returns(closes)
    assert f.iloc[0, 0] == pytest.approx(0.10)
    assert f.iloc[1, 0] == pytest.approx(0.10)
    assert np.isnan(f.iloc[2, 0])


# ------------------------------------------------------------------ métriques
def test_sharpe_and_tstat():
    r = [0.01, -0.01, 0.02, -0.02]
    assert sharpe(r, 252) == pytest.approx(0.0, abs=1e-12)
    assert t_stat(r) == pytest.approx(0.0, abs=1e-12)


def test_sharpe_constant_is_nan():
    assert np.isnan(sharpe([0.01, 0.01, 0.01], 252))


def test_max_drawdown_hand():
    r = [0.1, -0.2, 0.05]
    # equity : 1.10 → 0.88 → 0.924 ; dd max = 0.88/1.10 − 1 = −0.2
    assert max_drawdown(r) == pytest.approx(-0.2)


def test_total_return():
    assert total_return([0.1, 0.1]) == pytest.approx(0.21)


def test_dsr_bounds_and_monotonic():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 800)
    d1 = deflated_sharpe_ratio(r, 1)
    d10 = deflated_sharpe_ratio(r, 10)
    d100 = deflated_sharpe_ratio(r, 100)
    assert 0.0 <= d100 <= d10 <= d1 <= 1.0
    assert d1 > 0.9


def test_dsr_short_is_nan():
    assert np.isnan(deflated_sharpe_ratio([0.01, 0.02], 1))


def test_summarize_keys():
    r = pd.Series([0.001, -0.002, 0.003, 0.0] * 50)
    s = summarize(r, pd.Series(0.1, index=r.index), 6240, n_trials=3)
    for k in ("sharpe", "t_stat", "max_drawdown", "total_return", "dsr", "turnover", "n_bars"):
        assert k in s
    assert s["n_trials"] == 3


# ------------------------------------------------------------------ walk-forward
def test_folds_chronological_and_purged():
    dates = pd.date_range("2015-01-01", "2021-12-31", freq="D", tz="UTC")
    folds = purged_folds(dates, h=24)
    assert len(folds) >= 5
    for f in folds:
        assert f.i_train.max() < f.i_valid.min() < f.i_test.min()
        assert f.i_train.max() + 24 < f.i_valid.min()
        assert f.i_valid.max() + 24 < f.i_test.min()
        assert f.test_start <= f.test_end


def test_folds_tests_disjoint_and_ordered():
    dates = pd.date_range("2015-01-01", "2021-12-31", freq="D", tz="UTC")
    folds = purged_folds(dates, h=4)
    for a, b in pairwise(folds):
        assert a.i_test.max() < b.i_test.min()


def test_folds_count_on_daily_grid():
    dates = pd.date_range("2015-01-01", "2021-12-31", freq="D", tz="UTC")
    assert len(purged_folds(dates, h=4)) == 9


def test_folds_h_reduces_train():
    dates = pd.date_range("2015-01-01", "2021-12-31", freq="D", tz="UTC")
    a = purged_folds(dates, h=1)
    b = purged_folds(dates, h=24)
    assert len(a[0].i_train) > len(b[0].i_train)
    assert len(a[0].i_train) - len(b[0].i_train) == 23


def test_folds_on_real_1h_dates():
    p = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "panels" / "fx_1h.parquet", columns=["ts"])
    p = p[p["ts"] <= pd.Timestamp("2021-12-31 23:59:59", tz="UTC")]
    dates = pd.DatetimeIndex(sorted(p["ts"].unique()))
    folds = purged_folds(dates, h=24)
    assert len(folds) == 9
    for f in folds:
        assert dates[f.i_train.max()] < dates[f.i_valid.min()] if len(f.i_valid) else True
        assert f.i_test.max() < len(dates)


# ------------------------------------------------------------------ registre
def test_registry_chain(tmp_path):
    p = tmp_path / "trials.jsonl"
    assert count_trials(p) == 0 and verify_chain(p)
    e1 = preregister(p, {"id": "E1", "hypothese": "test 1", "n": 1})
    e2 = preregister(p, {"id": "E2", "hypothese": "test 2", "n": 2})
    assert count_trials(p) == 2
    assert verify_chain(p)
    assert e2["prev_hash"] == e1["hash"]
    ch = load_chain(p)
    assert ch[0]["id"] == "E1" and ch[1]["id"] == "E2"
    assert e1["hash"] != e2["hash"]


def test_registry_tamper_detected(tmp_path):
    p = tmp_path / "trials.jsonl"
    preregister(p, {"id": "E1", "v": 1})
    preregister(p, {"id": "E2", "v": 2})
    txt = p.read_text(encoding="utf-8").replace('"v": 1', '"v": 9')
    p.write_text(txt, encoding="utf-8")
    assert not verify_chain(p)


def test_registry_deterministic_hash(tmp_path):
    p1 = tmp_path / "a.jsonl"
    p2 = tmp_path / "b.jsonl"
    e1 = preregister(p1, {"id": "X", "z": 1, "a": 2})
    e2 = preregister(p2, {"a": 2, "z": 1, "id": "X"})
    assert e1["hash"] == e2["hash"]
