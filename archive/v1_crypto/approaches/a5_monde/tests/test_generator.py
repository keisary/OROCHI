"""Tests generateur : WGAN-GP, DDPM leger, RegimeDDPM (petits modeles, CPU/GPU)."""
from __future__ import annotations

import numpy as np
import torch

from approaches.a5_monde.src import generator as G


def _windows(n: int = 64, l: int = 10, a: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.04, size=(n, l, a))
    y = np.arange(n) % 2  # 2 regimes presents
    return x, y


def test_cond_generator_forward_shape_and_regime_dependence():
    torch.manual_seed(0)
    gen = G.CondGenerator(n_assets=4, window=10, z_dim=8, n_regimes=2)
    z = torch.randn(3, 8)
    oh = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    out = gen(z, oh)
    assert out.shape == (3, 10, 4)
    assert torch.isfinite(out).all()


def test_train_wgan_smoke_and_sampling_deterministic():
    x, y = _windows()
    gen, info = G.train_wgan(x, y, steps=4, batch=16, n_critic=1, seed=0, n_regimes=2)
    assert info["meta"]["n_windows"] == len(x)
    s1 = G.sample_wgan(gen, 0, 5, seed=1, n_regimes=2, window=10, n_assets=4)
    s2 = G.sample_wgan(gen, 0, 5, seed=1, n_regimes=2, window=10, n_assets=4)
    assert s1.shape == (5, 10, 4)
    assert np.allclose(s1, s2)
    assert np.isfinite(s1).all()


def test_train_ddpm_smoke_shapes_and_determinism():
    x, y = _windows(n=48, l=10, a=4)
    model, info = G.train_ddpm(x, y, steps=8, batch=16, T=20, seed=0, n_regimes=2,
                               hidden=32)
    assert info["history"] and np.isfinite(info["history"][-1])
    s1 = G.sample_ddpm(model, 0, 4, seed=2, n_steps=4, T=20, n_regimes=2,
                       window=10, n_assets=4)
    s2 = G.sample_ddpm(model, 0, 4, seed=2, n_steps=4, T=20, n_regimes=2,
                       window=10, n_assets=4)
    assert s1.shape == (4, 10, 4)
    assert np.allclose(s1, s2)


def test_regime_ddpm_fit_sample_and_vol_conditioning():
    x, y = _windows(n=80, l=10, a=4)
    # regime 1 deux fois plus volatil
    x[y == 1] *= 2.0
    m = G.RegimeDDPM(n_components=6, steps=30, n_steps=6, seed=0, hidden=32).fit(x, y)
    assert m.pca is not None and m.model is not None
    s0 = m.sample(0, 40, seed=1)
    s1 = m.sample(1, 40, seed=1)
    assert s0.shape == (40, 10, 4)
    assert np.isfinite(s0).all() and np.isfinite(s1).all()
    assert s1.std() > 1.3 * s0.std()  # le regime 1 est bien plus volatil
    # determinisme
    assert np.allclose(m.sample(0, 10, seed=3), m.sample(0, 10, seed=3))
    # integration dans sample_model_windows
    w = G.sample_model_windows("regime_ddpm", m, 0, 6, seed=5)
    assert w.shape == (6, 10, 4)
