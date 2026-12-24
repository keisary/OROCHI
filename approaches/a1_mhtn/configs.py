"""A1 MHTN — essais pré-enregistrés (config figée AVANT évaluation).

Chaque essai = une config complète (TF, fenêtre TCN, échantillonnage, horizon de trading, seed).
Le registre SHA-256 (`registry/trials.jsonl`) reçoit la config au moment du lancement.
"""

from __future__ import annotations

BASE: dict = {
    "channels": 16,
    "dilations": (1, 2, 4),
    "kernel": 3,
    "dropout": 0.1,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "max_epochs": 6,
    "patience": 2,
    "loss_weights": (1.0, 1.0, 1.0),
    "seed": 0,
}

TRIALS: dict[str, dict] = {
    # ---- 1h : horizon de trading h* (et pas d'échantillonnage = h*)
    "A1-E01": {
        **BASE,
        "tf": "1h",
        "T": 24,
        "stride": 24,
        "h_star": 24,
        "note": "base 1h, T=1 jour, rebalance 24 barres",
    },
    "A1-E02": {**BASE, "tf": "1h", "T": 24, "stride": 8, "h_star": 8, "note": "1h, T=1 jour, rebalance 8 barres"},
    "A1-E03": {**BASE, "tf": "1h", "T": 24, "stride": 4, "h_star": 4, "note": "1h, T=1 jour, rebalance 4 barres"},
    "A1-E04": {**BASE, "tf": "1h", "T": 48, "stride": 24, "h_star": 24, "note": "1h, T=2 jours, rebalance 24 barres"},
    "A1-E05": {**BASE, "tf": "1h", "T": 24, "stride": 24, "h_star": 24, "seed": 1, "note": "A1-E01 seed 1"},
    "A1-E06": {**BASE, "tf": "1h", "T": 24, "stride": 24, "h_star": 24, "seed": 2, "note": "A1-E01 seed 2"},
    # ---- 4h
    "A1-E11": {
        **BASE,
        "tf": "4h",
        "T": 12,
        "stride": 12,
        "h_star": 12,
        "note": "base 4h, T=2 jours, rebalance 12 barres (48 h)",
    },
    "A1-E12": {
        **BASE,
        "tf": "4h",
        "T": 12,
        "stride": 6,
        "h_star": 6,
        "note": "4h, T=2 jours, rebalance 6 barres (24 h)",
    },
    "A1-E13": {
        **BASE,
        "tf": "4h",
        "T": 12,
        "stride": 2,
        "h_star": 2,
        "note": "4h, T=2 jours, rebalance 2 barres (8 h)",
    },
    "A1-E14": {**BASE, "tf": "4h", "T": 24, "stride": 12, "h_star": 12, "note": "4h, T=4 jours, rebalance 12 barres"},
    "A1-E15": {**BASE, "tf": "4h", "T": 12, "stride": 12, "h_star": 12, "seed": 1, "note": "A1-E11 seed 1"},
    "A1-E16": {**BASE, "tf": "4h", "T": 12, "stride": 12, "h_star": 12, "seed": 2, "note": "A1-E11 seed 2"},
}
