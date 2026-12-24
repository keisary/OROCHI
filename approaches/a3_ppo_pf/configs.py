"""A3 PPO-PF — essais pré-enregistrés (config figée AVANT évaluation)."""

from __future__ import annotations

BASE: dict = {
    "hidden": 32,
    "layers": 1,
    "iterations": 30,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "lr": 1e-3,
    "ppo_epochs": 4,
    "vf_coef": 0.5,
    "ent_coef": 0.0,
    "reward_scale": 100.0,
    "init_log_std": -1.0,
    "init_alpha": 2.0,
    "seed": 0,
}

TRIALS: dict[str, dict] = {
    # ---- 1h
    "A3-E01": {**BASE, "tf": "1h", "stride": 24, "note": "base 1h, décision/rebalance 24 barres (1 j)"},
    "A3-E02": {**BASE, "tf": "1h", "stride": 8, "note": "1h, rebalance 8 barres"},
    "A3-E03": {**BASE, "tf": "1h", "stride": 4, "note": "1h, rebalance 4 barres"},
    "A3-E04": {**BASE, "tf": "1h", "stride": 24, "hidden": 64, "note": "1h, capacité ×2 (hidden 64)"},
    "A3-E05": {**BASE, "tf": "1h", "stride": 24, "seed": 1, "note": "A3-E01 seed 1"},
    "A3-E06": {**BASE, "tf": "1h", "stride": 24, "seed": 2, "note": "A3-E01 seed 2"},
    # ---- 4h
    "A3-E11": {**BASE, "tf": "4h", "stride": 12, "note": "base 4h, rebalance 12 barres (48 h)"},
    "A3-E12": {**BASE, "tf": "4h", "stride": 6, "note": "4h, rebalance 6 barres (24 h)"},
    "A3-E13": {**BASE, "tf": "4h", "stride": 2, "note": "4h, rebalance 2 barres (8 h)"},
    "A3-E14": {**BASE, "tf": "4h", "stride": 12, "hidden": 64, "note": "4h, capacité ×2 (hidden 64)"},
    "A3-E15": {**BASE, "tf": "4h", "stride": 12, "seed": 1, "note": "A3-E11 seed 1"},
    "A3-E16": {**BASE, "tf": "4h", "stride": 12, "seed": 2, "note": "A3-E11 seed 2"},
}
