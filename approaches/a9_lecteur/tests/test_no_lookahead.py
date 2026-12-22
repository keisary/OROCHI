import numpy as np
import pandas as pd

from approaches.a9_lecteur.src.sentiment import fng_features
from approaches.a9_lecteur.src.strategy import regime_signal, signed_basket_weights


def test_fng_features_no_lookahead(fng_series, bar_dates):
    base = fng_features(fng_series, bar_dates, lag_days=1)
    cutoff = pd.Timestamp("2024-06-01", tz="UTC")
    mutated = fng_series.copy()
    mutated.loc[mutated.index > cutoff] = 99.0
    alt = fng_features(mutated, bar_dates, lag_days=1)

    # modifier le futur ne change aucune feature jusqu'au cutoff inclus
    pd.testing.assert_frame_equal(base.loc[:cutoff], alt.loc[:cutoff])
    # ... mais change bien les features futures (le test n'est pas trivial)
    assert not base.loc[cutoff + pd.Timedelta(days=2):, "fng_value"].equals(
        alt.loc[cutoff + pd.Timedelta(days=2):, "fng_value"]
    )


def test_shift_features_changes_weights(fng_series, bar_dates):
    feat = fng_features(fng_series, bar_dates, lag_days=1)
    elig = pd.DataFrame(True, index=bar_dates, columns=["AAAUSDT", "BBBUSDT"])
    sig = regime_signal(feat["fng_z"], mode="long_short", threshold=0.0)
    w1 = signed_basket_weights(sig, elig)
    w2 = signed_basket_weights(sig.shift(1), elig)
    # décaler la feature d'une barre change les poids sur une partie des dates
    diff = (w1 - w2).abs().sum(axis=1)
    assert (diff > 0).sum() > 0
    # déterminisme : les poids ne dépendent que de la feature du jour
    assert np.allclose(w1.loc["2024-06-01"].to_numpy(), w2.loc["2024-06-02"].to_numpy())


def test_no_lookahead_in_weights(fng_series, bar_dates):
    feat = fng_features(fng_series, bar_dates, lag_days=1)
    elig = pd.DataFrame(True, index=bar_dates, columns=["AAAUSDT"])
    w_base = signed_basket_weights(regime_signal(feat["fng_z"]), elig)

    cutoff = pd.Timestamp("2024-09-01", tz="UTC")
    mutated = fng_series.copy()
    mutated.loc[mutated.index >= cutoff] = 5.0
    feat_mut = fng_features(mutated, bar_dates, lag_days=1)
    w_mut = signed_basket_weights(regime_signal(feat_mut["fng_z"]), elig)

    # poids jusqu'au cut-off strictement inchangés (la feature du cutoff lit J-1)
    pd.testing.assert_frame_equal(w_base.loc[:cutoff], w_mut.loc[:cutoff])
    assert not w_base.loc[cutoff + pd.Timedelta(days=5):].equals(
        w_mut.loc[cutoff + pd.Timedelta(days=5):]
    )
