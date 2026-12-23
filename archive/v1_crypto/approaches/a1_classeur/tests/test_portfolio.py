"""Tests portefeuille (deciles dollar-neutres) et evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from approaches.a1_classeur.src.features import pivot
from approaches.a1_classeur.src.portfolio import (decile_weights, evaluate_weights, oos_mask,
                                                   score_weights, weights_from_scores)


@pytest.fixture()
def toy():
    dates = pd.date_range("2021-01-01", periods=40, freq="D", tz="UTC")
    syms = [f"S{i}" for i in range(20)]
    rng = np.random.default_rng(3)
    scores = pd.DataFrame(rng.normal(size=(len(dates), len(syms))), index=dates, columns=syms)
    elig = pd.DataFrame(True, index=dates, columns=syms)
    elig.iloc[:5, 0] = False  # un nom ineligible au debut
    return scores, elig


def test_decile_weights_dollar_neutral_and_extremes(toy):
    scores, elig = toy
    w = decile_weights(scores, elig, decile=0.1)
    # 20 noms eligibles -> k=2 longs / 2 shorts, |w|=1 (somme des valeurs absolues)
    for i, ts in enumerate(w.index):
        row = w.loc[ts]
        assert np.isclose(row.sum(), 0.0, atol=1e-12)
        assert np.isclose(row.abs().sum(), 1.0, atol=1e-12)
        # 20 noms eligibles -> k=2 ; 19 noms (S0 ineligible les 5 premiers jours) -> k=1
        k = 1 if i < 5 else 2
        assert (row > 0).sum() == k and (row < 0).sum() == k
        s = scores.loc[ts].where(elig.loc[ts]).dropna()
        assert set(row[row > 0].index) == set(s.nlargest(k).index)
        assert set(row[row < 0].index) == set(s.nsmallest(k).index)
        # ineligible -> poids nul
        assert (row[~elig.loc[ts]] == 0).all()
    assert w.iloc[0]["S0"] == 0.0
    # decile=0.25 -> k=5
    w5 = decile_weights(scores, elig, decile=0.25)
    assert (w5.iloc[10] > 0).sum() == 5 and np.isclose(w5.iloc[10].abs().sum(), 1.0)


def test_score_weights_dollar_neutral_and_signed(toy):
    scores, elig = toy
    w = score_weights(scores, elig)
    for ts in w.index:
        row = w.loc[ts]
        assert np.isclose(row.sum(), 0.0, atol=1e-10)
        assert np.isclose(row.abs().sum(), 1.0, atol=1e-10)
    # signe = signe du score demeane par date
    s = scores.where(elig)
    dm = s.sub(s.mean(axis=1), axis=0)
    prod = (w * dm).iloc[5:].to_numpy()
    assert (prod[np.abs(prod) > 1e-12] > 0).all()
    # poids nuls sur les noms ineligibles
    assert (w.iloc[:5]["S0"] == 0).all()


def test_weights_from_scores_dispatch(toy):
    scores, elig = toy
    a = weights_from_scores(scores, elig, "decile")
    b = weights_from_scores(scores, elig, "score")
    assert a.shape == scores.shape == b.shape
    with pytest.raises(ValueError):
        weights_from_scores(scores, elig, "nope")


def test_evaluate_weights_accounting_and_stress(panel):
    closes = pivot(panel, "close")
    dates = closes.index
    syms = list(closes.columns)
    rng = np.random.default_rng(11)
    scores = pd.DataFrame(rng.normal(size=(len(dates), len(syms))), index=dates, columns=syms)
    elig = pd.DataFrame(True, index=dates, columns=syms)
    w = decile_weights(scores, elig, decile=0.2)
    mask = oos_mask(len(dates), train=150, test=60, embargo=7)
    ev = evaluate_weights(w, closes, None, mask, n_trials=1, mults=(1.0, 2.0))
    assert ev["n_periods"] == int(mask.sum())
    assert np.isfinite(ev["sharpe"]) and np.isfinite(ev["t"]) and np.isfinite(ev["dsr"])
    assert 0.0 <= ev["dsr"] <= 1.0
    # couts x2 -> Sharpe inferieur (turnover non nul)
    assert ev["turnover"] > 0
    assert ev["sharpe_x2.0"] < ev["sharpe_x1.0"]
    # poids nuls -> rendement nul
    ev0 = evaluate_weights(w * 0.0, closes, None, mask, n_trials=1, mults=(1.0,))
    assert ev0["total_return"] == 0.0 and ev0["turnover"] == 0.0
