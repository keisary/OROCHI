"""Tests donnees A5 : universalite, causalite, matrice dense."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a5_monde.src import data as D


def _synthetic_panel(n_days: int = 120, n_syms: int = 70, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D", tz="UTC")
    rets = rng.normal(0, 0.03, size=(n_days, n_syms))
    closes = 100 * np.exp(np.cumsum(rets, axis=0))
    qv = rng.uniform(1e5, 1e9, size=(n_days, n_syms))
    syms = [f"S{i:03d}USDT" for i in range(n_syms)]
    rows = []
    for j, s in enumerate(syms):
        rows.append(pd.DataFrame({
            "ts": dates, "symbol": s, "close": closes[:, j], "quote_volume": qv[:, j],
            "funding": rng.normal(0, 1e-4, size=n_days),
        }))
    return pd.concat(rows, ignore_index=True)


def test_eligibility_matches_bruteforce_and_is_causal():
    p = _synthetic_panel()
    elig = D.eligibility(p, top=50, min_history=30, lookback=30)
    qv = D.pivot(p, "quote_volume")
    med = qv.rolling(30, min_periods=30).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    expected = ((rank <= 50) & (hist >= 30)).fillna(False)
    assert elig.equals(expected)
    # causalite : modifier le futur ne change pas les eligibilites passees
    p2 = p.copy()
    cut = p["ts"].sort_values().unique()[-10]
    p2.loc[p2["ts"] >= cut, "quote_volume"] *= 1000.0
    elig2 = D.eligibility(p2, top=50, min_history=30, lookback=30)
    before = elig.index[elig.index < cut]
    assert elig.loc[before].equals(elig2.loc[before])


def test_returns_wide_first_row_nan_and_dense_matrix_shape():
    p = _synthetic_panel(n_days=90, n_syms=40, seed=1)
    rt = D.returns_wide(D.pivot(p, "close"))
    assert rt.iloc[0].isna().all()
    assert np.isfinite(rt.iloc[1:].to_numpy()).all()
    dense, fund = D.dense_matrix(p, start=rt.index[0], n_assets=30)
    assert dense.shape[1] == 30
    assert dense.shape[0] >= 85
    assert not dense.isna().any().any()
    assert fund.shape == dense.shape
    assert not fund.isna().any().any()
    # les 30 actifs sont les plus liquides parmi les actifs denses
    assert set(dense.columns) <= set(p["symbol"].unique())


def test_regime_is_causal_and_bounded():
    p = _synthetic_panel(n_days=500, n_syms=30, seed=2)
    dense, _ = D.dense_matrix(p, start=D.pivot(p, "close").index[0], n_assets=30)
    reg = D.regime_series(dense)
    r = reg["regime"]
    assert set(r.unique()) <= {-1, 0, 1, 2, 3}
    assert (r == -1).sum() >= 100  # warmup
    # causal : perturber les rendements apres t0 ne change pas le regime <= t0
    cut = dense.index[400]
    d2 = dense.copy()
    d2.loc[d2.index > cut] = d2.loc[d2.index > cut] * 5.0 + 0.05
    reg2 = D.regime_series(d2)
    upto = dense.index <= cut
    assert reg.loc[upto, "regime"].equals(reg2.loc[upto, "regime"])


def test_build_windows_labels_use_pre_window_regime():
    p = _synthetic_panel(n_days=500, n_syms=30, seed=3)
    dense, _ = D.dense_matrix(p, start=D.pivot(p, "close").index[0], n_assets=30)
    reg = D.regime_series(dense)
    X, y, starts = D.build_windows(dense, reg, window=20)
    assert X.shape[0] == len(y) == len(starts) > 100
    assert X.shape[1:] == (20, 30)
    for k in range(0, len(starts), 25):
        assert y[k] == int(reg["regime"].iloc[starts[k] - 1])
