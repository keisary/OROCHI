"""A8 — tests du signal : quantiles, orientation, lissage, no-lookahead des poids."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signal import (apply_eligibility, composite, quantile_weights, smooth_weights, xs_z)


def _frames(n_days: int = 80, n_sym: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D", tz="UTC")
    syms = [f"S{i:02d}USDT" for i in range(n_sym)]
    # marche commun + idio
    mkt = rng.normal(0, 1, n_days)
    F = {
        "a": pd.DataFrame(mkt[:, None] + rng.normal(0, 1, (n_days, n_sym)), index=dates, columns=syms),
        "b": pd.DataFrame(rng.normal(0, 1, (n_days, n_sym)), index=dates, columns=syms),
    }
    return dates, syms, F


def test_quantile_weights_structure():
    dates, syms, F = _frames()
    score = composite(F, {"a": 1.0, "b": 0.5})
    w = quantile_weights(score, frac=0.2, min_names=10, max_side=8)
    k = int(np.floor(0.2 * 30))  # 6 par jambe
    gross = w.abs().sum(axis=1)
    assert np.allclose(gross, 1.0)
    assert np.allclose(w.sum(axis=1), 0.0, atol=1e-12)
    nz = (w != 0).sum(axis=1)
    assert (nz == 2 * k).all()
    for i in range(len(dates)):
        longs = w.columns[w.iloc[i] > 0]
        shorts = w.columns[w.iloc[i] < 0]
        assert len(longs) == k and len(shorts) == k
        # les longs ont les meilleurs scores, les shorts les pires
        assert score.iloc[i][longs].min() >= score.iloc[i][shorts].max()
    # garde-fou : trop peu de noms valides -> poids nuls
    sparse = score.copy()
    sparse.iloc[:, 5:] = np.nan
    w2 = quantile_weights(sparse, frac=0.2, min_names=10)
    assert (w2 == 0).all().all()


def test_composite_orientation():
    dates, syms, F = _frames(seed=2)
    s_pos = composite(F, {"a": 1.0})
    s_neg = composite(F, {"a": -1.0})
    assert np.allclose(s_pos.fillna(0), -s_neg.fillna(0))
    w_pos = quantile_weights(s_pos)
    w_neg = quantile_weights(s_neg)
    # inverser le score inverse exactement les poids (hors egalites)
    assert np.allclose(w_pos.to_numpy(), -w_neg.to_numpy())
    assert np.nanmax(xs_z(F["a"]).abs().to_numpy()) <= 3.0 + 1e-12


def test_no_lookahead_weights_shifted_features():
    """Decaler les features d'un jour decale les poids d'un jour (et les change)."""
    dates, syms, F = _frames(seed=3)
    score = composite(F, {"a": 1.0, "b": -0.5})
    w = quantile_weights(score)
    F_shift = {k: v.shift(1) for k, v in F.items()}
    score_shift = composite(F_shift, {"a": 1.0, "b": -0.5})
    w_shift = quantile_weights(score_shift)
    assert not np.allclose(w.iloc[1:].to_numpy(), w_shift.iloc[1:].to_numpy())
    # w_shift[t] == w[t-1] : la decision est bien decalee d'une barre
    np.testing.assert_allclose(w_shift.iloc[1:].to_numpy(), w.iloc[:-1].to_numpy())


def test_no_lookahead_weights_future_perturbation():
    dates, syms, F = _frames(seed=4)
    t = 40
    w0 = quantile_weights(composite(F, {"a": 1.0, "b": -0.5}))
    F_mod = {k: v.copy() for k, v in F.items()}
    F_mod["a"].iloc[t + 1:] = F_mod["a"].iloc[t + 1:] * -3.0 + 7.0
    F_mod["b"].iloc[t + 1:] = np.nan
    w1 = quantile_weights(composite(F_mod, {"a": 1.0, "b": -0.5}))
    pd.testing.assert_frame_equal(w0.iloc[: t + 1], w1.iloc[: t + 1])


def test_smooth_weights_causal_and_turnover():
    dates, syms, F = _frames(seed=5)
    raw = quantile_weights(composite(F, {"a": 1.0}))
    sm = smooth_weights(raw, 10)
    assert np.allclose(sm.abs().sum(axis=1), 1.0)
    tr_raw = raw.diff().abs().sum(axis=1).iloc[1:].mean()
    tr_sm = sm.diff().abs().sum(axis=1).iloc[1:].mean()
    assert tr_sm < 0.6 * tr_raw
    # causal : modifier raw apres t ne change pas sm <= t
    t = 50
    raw2 = raw.copy()
    raw2.iloc[t + 1:] = raw2.iloc[t + 1:] * -1.0
    sm2 = smooth_weights(raw2, 10)
    pd.testing.assert_frame_equal(sm.iloc[: t + 1], sm2.iloc[: t + 1])


def test_apply_eligibility_zeros_and_renorms():
    dates, syms, F = _frames(seed=6)
    w = quantile_weights(composite(F, {"a": 1.0, "b": 0.5}))
    elig = pd.DataFrame(True, index=dates, columns=syms)
    elig.iloc[:, ::2] = False  # un nom sur deux exclu
    elig.iloc[:5, :] = False   # 5 premiers jours : univers vide
    we = apply_eligibility(w, elig)
    excl = list(elig.columns[::2])
    assert (we[excl] == 0).all().all()
    assert (we.where(~elig, 0) == 0).all().all()
    assert (we.iloc[:5] == 0).all().all()
    ok_days = we.abs().sum(axis=1) > 0
    assert np.allclose(we[ok_days].abs().sum(axis=1), 1.0)
    assert np.isfinite(we.to_numpy()).all()
