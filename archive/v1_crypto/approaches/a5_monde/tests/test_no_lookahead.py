"""Tests anti look-ahead A5 : features causales, predictions et poids sensibles au shift."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a5_monde.src.features import FEATURE_COLS, build_dataset, compute_features
from approaches.a5_monde.src.trading import fit_model, predict_df, scores_to_weights


def _rets(n_days: int = 160, n_syms: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D", tz="UTC")
    # marche + idio pour avoir du signal cross-sectionnel
    mkt = rng.normal(0, 0.03, size=n_days)
    data = mkt[:, None] + rng.normal(0, 0.02, size=(n_days, n_syms))
    return pd.DataFrame(data, index=dates, columns=[f"S{j}" for j in range(n_syms)])


def test_features_at_t_ignore_future_returns():
    r = _rets()
    f1 = compute_features(r)
    cut = r.index[100]
    r2 = r.copy()
    r2.loc[r2.index > cut] = -3.0 * r2.loc[r2.index > cut] + 0.07
    f2 = compute_features(r2)
    for c in FEATURE_COLS:
        a = f1[c].loc[f1[c].index <= cut]
        b = f2[c].loc[f2[c].index <= cut]
        pd.testing.assert_frame_equal(a, b)
    # et les features futures ont bien change
    assert not np.allclose(f1["ret_1"].loc[f1["ret_1"].index > cut].to_numpy(),
                           f2["ret_1"].loc[f2["ret_1"].index > cut].to_numpy())


def test_shifting_features_one_bar_changes_predictions_and_weights():
    r = _rets()
    train_dates = r.index[:110]
    test_dates = r.index[120:140]

    ds_train = build_dataset(r, None, train_dates)
    model = fit_model(ds_train, seed=0)

    ds_test = build_dataset(r, None, test_dates, require_label=False)
    p1 = predict_df(model, ds_test)
    tmp = ds_test[["date", "symbol"]].copy()
    tmp["score"] = p1
    w1 = scores_to_weights(tmp.pivot_table(index="date", columns="symbol", values="score"))

    # decalage d'une barre : les rendements sont shift(1) -> features decalees
    r_shift = r.shift(1).dropna(how="all")
    ds_test_s = build_dataset(r_shift, None, test_dates, require_label=False)
    p2 = predict_df(model, ds_test_s)
    tmp2 = ds_test_s[["date", "symbol"]].copy()
    tmp2["score"] = p2
    w2 = scores_to_weights(tmp2.pivot_table(index="date", columns="symbol", values="score"))

    assert np.abs(p1 - p2).max() > 1e-6
    assert not np.allclose(w1.reindex_like(w2).fillna(0.0).to_numpy(), w2.to_numpy())


def test_label_uses_only_next_bar_and_no_leakage_into_train_end():
    r = _rets()
    dates = r.index
    # le label a t = rendement t+1 : modifier r[t+1..] ne change pas le label a t
    ds1 = build_dataset(r, None, dates[60:80])
    r2 = r.copy()
    cut = dates[75]
    r2.loc[r2.index > cut] = 0.5  # changement massif apres cut
    ds2 = build_dataset(r2, None, dates[60:80])
    # pour les dates < cut, fwd_ret est identique tant que t+1 <= cut
    a = ds1[ds1["date"] < cut].set_index(["date", "symbol"])["fwd_ret"]
    b = ds2[ds2["date"] < cut].set_index(["date", "symbol"])["fwd_ret"]
    pd.testing.assert_series_equal(a, b, check_names=False)
    # la date cut-1 utilise le rendement a cut (encore reel), donc identique aussi
    assert np.allclose(
        ds1[ds1["date"] == cut - pd.Timedelta(days=1)]
        .sort_values("symbol")["fwd_ret"].to_numpy(),
        ds2[ds2["date"] == cut - pd.Timedelta(days=1)]
        .sort_values("symbol")["fwd_ret"].to_numpy(),
    )
