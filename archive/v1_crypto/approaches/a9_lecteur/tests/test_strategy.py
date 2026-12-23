import numpy as np
import pandas as pd

from approaches.a9_lecteur.src.strategy import (
    eligibility,
    oos_mask,
    regime_signal,
    signed_basket_weights,
    truncate_dev,
    walkforward_logistic_signal,
)


def _synthetic_panel(days: int = 45) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=days, freq="D", tz="UTC")
    rows = []
    for d_i, ts in enumerate(dates):
        rows.append({"ts": ts, "symbol": "AAAUSDT", "close": 10.0 + 0.1 * d_i,
                     "quote_volume": 1000.0})
        rows.append({"ts": ts, "symbol": "BBBUSDT", "close": 20.0 + 0.1 * d_i,
                     "quote_volume": 500.0})
        if d_i >= 10:  # CCC: 35 jours d'historique à la fin
            rows.append({"ts": ts, "symbol": "CCCUSDT", "close": 5.0 + 0.1 * d_i,
                         "quote_volume": 5000.0})
    return pd.DataFrame(rows)


def test_eligibility_top_volume_and_history():
    panel = _synthetic_panel(45)
    elig = eligibility(panel, top=2, min_history=30, lookback=30)
    dates = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    assert elig.index.equals(dates)
    # avant 30 observations de volume : personne n'est éligible
    assert not elig.iloc[:29].any().any()
    # au jour 40 (index 39), CCC a 30 jours d'historique -> entre dans le top 2
    d39 = dates[39]
    d38 = dates[38]
    assert set(elig.columns[elig.loc[d39]]) == {"AAAUSDT", "CCCUSDT"}
    assert set(elig.columns[elig.loc[d38]]) == {"AAAUSDT", "BBBUSDT"}


def test_weights_bounds_and_signs():
    dates = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
    elig = pd.DataFrame(True, index=dates, columns=["A", "B", "C", "D"])
    elig.loc[dates[0], "D"] = False
    sig = pd.Series([1.0, -1.0, 0.0], index=dates)
    w = signed_basket_weights(sig, elig)
    # jour long : 3 actifs éligibles -> +1/3 chacun, D exclus
    assert np.allclose(w.loc[dates[0]].to_numpy(), [1 / 3, 1 / 3, 1 / 3, 0.0])
    assert abs(w.loc[dates[0]].abs().sum() - 1.0) < 1e-12
    # jour short : -1/4 chacun, |w| = 1 (short-only les jours négatifs)
    assert np.allclose(w.loc[dates[1]].to_numpy(), [-0.25] * 4)
    assert abs(w.loc[dates[1]].sum() + 1.0) < 1e-12
    assert abs(w.loc[dates[1]].abs().sum() - 1.0) < 1e-12
    # jour cash : tout à zéro
    assert np.allclose(w.loc[dates[2]].to_numpy(), 0.0)


def test_regime_signal_modes():
    z = pd.Series([1.2, 0.0, -0.3, np.nan])
    lo = regime_signal(z, "long_only")
    ls = regime_signal(z, "long_short")
    assert list(lo) == [1.0, 0.0, 0.0, 0.0]
    assert list(ls) == [1.0, 0.0, -1.0, 0.0]


def test_oos_mask_purged_protocol():
    n = 1000
    mask = oos_mask(n, train=365, test=90, embargo=7)
    assert mask.dtype == bool
    assert mask.sum() == n - (365 + 7)
    assert not mask[:372].any()
    assert mask[372:].all()
    # l'embargo (365..371) n'est jamais dans l'OOS
    assert not mask[365:372].any()


def test_truncate_dev_excludes_holdout():
    dates = pd.to_datetime([
        "2026-05-30", "2026-05-31", "2026-06-01", "2026-12-21",
    ], utc=True)
    panel = pd.DataFrame({"ts": dates, "symbol": ["BTCUSDT"] * 4, "close": [1.0, 2.0, 3.0, 4.0]})
    out = truncate_dev(panel, "2026-05-31")
    assert len(out) == 2
    assert pd.to_datetime(out["ts"], utc=True).max() == pd.Timestamp("2026-05-31", tz="UTC")


def test_walkforward_logistic_no_future_leak():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2022-01-01", periods=600, freq="D", tz="UTC")
    symbols = ["AAAUSDT", "BBBUSDT"]
    rets = rng.normal(0.0, 0.02, size=(len(dates), len(symbols)))
    closes = pd.DataFrame(10.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=symbols)
    elig = pd.DataFrame(True, index=dates, columns=symbols)
    features = pd.DataFrame({
        "f1": np.sin(np.arange(len(dates)) / 10.0),
        "f2": rng.normal(0.0, 1.0, len(dates)),
    }, index=dates)

    sig1 = walkforward_logistic_signal(features, closes, elig, train=365, test=90, embargo=7)
    assert (sig1.iloc[:372] == 0.0).all()
    assert set(np.unique(sig1.to_numpy())) <= {-1.0, 0.0, 1.0}

    # modifier les features après le premier fold test ne change pas ce fold
    mutated = features.copy()
    mutated.iloc[463:] = 99.0
    sig2 = walkforward_logistic_signal(mutated, closes, elig, train=365, test=90, embargo=7)
    assert (sig1.iloc[372:462] == sig2.iloc[372:462]).all()
