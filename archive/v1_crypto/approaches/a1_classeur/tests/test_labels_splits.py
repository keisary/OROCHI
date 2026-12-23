"""Tests labels, splits purges et univers eligible."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a1_classeur.src.features import cross_sectional_rank, forward_returns, pivot
from approaches.a1_classeur.src.portfolio import PROTO, eligibility, oos_mask
from socle.backtest.walkforward import purged_splits


def test_forward_returns_exact_and_never_in_features(panel):
    closes = pivot(panel, "close")
    fwd1 = forward_returns(closes, 1)
    sym = closes.columns[0]
    t = closes.index[100]
    manual = closes[sym].iloc[101] / closes[sym].iloc[100] - 1.0
    assert np.isclose(fwd1.loc[t, sym], manual)
    assert fwd1.iloc[-1].isna().all()  # pas de futur au-dela de la derniere barre
    fwd7 = forward_returns(closes, 7)
    manual7 = closes[sym].iloc[107] / closes[sym].iloc[100] - 1.0
    assert np.isclose(fwd7.loc[t, sym], manual7)
    assert fwd7.iloc[-7:].isna().all().all()


def test_cross_sectional_rank_is_per_date_and_respects_eligible(panel):
    closes = pivot(panel, "close")
    elig = eligibility(panel, top=5, min_history=30)
    rank = cross_sectional_rank(forward_returns(closes, 1), elig)
    # hors univers eligible : NaN
    assert rank.where(~elig).stack().dropna().empty
    row = rank.iloc[200].dropna()
    assert len(row) == int(elig.iloc[200].sum()) and len(row) == 5
    assert row.min() >= 0.2 - 1e-12 and row.max() <= 1.0 + 1e-12
    assert np.isclose(row.max(), 1.0)
    # le rang est bien monotone dans le label
    lab = forward_returns(closes, 1).iloc[200].reindex(row.index)
    assert row.sort_values().index.equals(lab.sort_values().index)


def test_purged_splits_embargo_and_no_overlap(panel):
    n = panel["ts"].nunique()
    folds = list(purged_splits(n, PROTO["train"], PROTO["test"], PROTO["embargo"]))
    assert len(folds) > 0
    prev_test_end = 0
    for tr_s, tr_e, te_s, te_e in folds:
        assert tr_e - tr_s == PROTO["train"]
        assert te_s - tr_e == PROTO["embargo"] >= 7  # >= horizon label max (7 j)
        assert tr_s < tr_e < te_s < te_e <= n
        assert te_s >= prev_test_end
        prev_test_end = te_e
    mask = oos_mask(n)
    assert mask.sum() == sum(te_e - te_s for *_x, te_s, te_e in folds)
    assert not mask[: PROTO["train"] + PROTO["embargo"]].any()


def test_eligibility_top_n_median_volume_and_history(panel):
    elig = eligibility(panel, top=3, min_history=30, lookback=30)
    qv = pivot(panel, "quote_volume")
    med = qv.rolling(30, min_periods=30).median()
    # avant 30 observations : personne n'est eligible
    assert not elig.iloc[:29].any().any()
    # a chaque date : au plus 3 noms, et ce sont les top 3 du median 30j
    for i in (40, 120, 250, len(elig) - 5):
        row = elig.iloc[i]
        assert row.sum() <= 3
        top3 = set(med.iloc[i].nlargest(3).index)
        assert set(row[row].index) == top3
    # historique >= 30 : un symbole avec seulement 10 barres n'est jamais eligible
    sub = panel[~((panel["symbol"] == "SYM00USDT") & (panel["ts"] > panel["ts"].unique()[100]))]
    elig2 = eligibility(sub, top=50, min_history=30)
    assert not elig2["SYM00USDT"].iloc[101:].any()
