"""Tests de causalite / absence de look-ahead pour A2."""
from __future__ import annotations

import numpy as np
import pandas as pd

from approaches.a2_porteur.src.signals import strategy_weights
from approaches.a2_porteur.tests.helpers import make_frames


def test_signal_uses_only_funding_up_to_t_minus_1():
    """Causalite : le poids de t ne depend que du funding <= t-1 (lag 1)."""
    idx, syms, closes, funding, elig = make_frames(n=14)
    w0 = strategy_weights(funding, closes, elig, window=3, lag=1)
    t_mod = 5
    f2 = funding.copy()
    f2.loc[idx[t_mod], syms[0]] += 0.002  # choc sur le funding de la date t_mod
    w1 = strategy_weights(f2, closes, elig, window=3, lag=1)
    # les poids jusqu'a t_mod inclus ne bougent pas (ils n'utilisent pas funding[t_mod])
    pd.testing.assert_frame_equal(w0.loc[idx[:t_mod + 1]], w1.loc[idx[:t_mod + 1]])
    # le poids de t_mod+1 utilise funding[t_mod] -> il change
    assert not np.allclose(w0.loc[idx[t_mod + 1]].to_numpy(), w1.loc[idx[t_mod + 1]].to_numpy())


def test_no_lookahead_future_perturbation_does_not_change_past_weights():
    """Modifier les donnees futures (funding, closes) ne change aucun poids passe."""
    idx, syms, closes, funding, elig = make_frames(n=18)
    w0 = strategy_weights(funding, closes, elig, window=3, lag=1, residualize=True)
    t0 = 9
    f2 = funding.copy()
    c2 = closes.copy()
    f2.iloc[t0 + 1:] *= 3.0
    c2.iloc[t0 + 1:] *= 2.0
    w1 = strategy_weights(f2, c2, elig, window=3, lag=1, residualize=True)
    pd.testing.assert_frame_equal(w0.loc[idx[:t0 + 1]], w1.loc[idx[:t0 + 1]])


def test_shift_features_by_one_bar_changes_weights():
    """Decaler les features d'une barre change les poids (pas de fuite / alignement)."""
    idx, syms, closes, funding, elig = make_frames(n=45)
    w0 = strategy_weights(funding, closes, elig, window=3, lag=1)
    w1 = strategy_weights(funding.shift(1), closes, elig, window=3, lag=1)
    a = w0.iloc[6:].to_numpy()
    b = w1.iloc[6:].to_numpy()
    assert a.shape == b.shape
    assert not np.allclose(a, b)
    # et degrader les closes (vol/momentum) change les poids de la variante z_vol
    wiggle = 1.0 + 0.02 * np.sin(0.9 * np.arange(len(idx)))[:, None]
    closes2 = closes * wiggle
    w2 = strategy_weights(funding, closes2, elig, window=3, lag=1, scheme="z_vol")
    w3 = strategy_weights(funding, closes, elig, window=3, lag=1, scheme="z_vol")
    assert w3.abs().sum(axis=1).gt(0).any()
    assert not np.allclose(w2.iloc[6:].to_numpy(), w3.iloc[6:].to_numpy())
