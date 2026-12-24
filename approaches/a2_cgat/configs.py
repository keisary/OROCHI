"""A2 CGAT — essais pré-enregistrés (config figée AVANT évaluation)."""

from __future__ import annotations

BASE: dict = {
    "d": 32,
    "heads": 2,
    "layers": 2,
    "dropout": 0.1,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_dates": 64,
    "max_epochs": 10,
    "patience": 3,
    "loss_weights": (1.0, 1.0, 1.0),
    "seed": 0,
}

TRIALS: dict[str, dict] = {
    # ---- 1h
    "A2-E01": {
        **BASE,
        "tf": "1h",
        "stride": 24,
        "h_star": 24,
        "note": "base 1h, GAT 2 couches d=32, rebalance 24 barres",
    },
    "A2-E02": {**BASE, "tf": "1h", "stride": 8, "h_star": 8, "note": "1h, rebalance 8 barres"},
    "A2-E03": {**BASE, "tf": "1h", "stride": 4, "h_star": 4, "note": "1h, rebalance 4 barres"},
    "A2-E04": {
        **BASE,
        "tf": "1h",
        "stride": 24,
        "h_star": 24,
        "d": 64,
        "heads": 4,
        "note": "1h, capacité ×2 (d=64, 4 têtes)",
    },
    "A2-E05": {**BASE, "tf": "1h", "stride": 24, "h_star": 24, "seed": 1, "note": "A2-E01 seed 1"},
    "A2-E06": {**BASE, "tf": "1h", "stride": 24, "h_star": 24, "seed": 2, "note": "A2-E01 seed 2"},
    # ---- 4h
    "A2-E11": {**BASE, "tf": "4h", "stride": 12, "h_star": 12, "note": "base 4h, rebalance 12 barres (48 h)"},
    "A2-E12": {**BASE, "tf": "4h", "stride": 6, "h_star": 6, "note": "4h, rebalance 6 barres (24 h)"},
    "A2-E13": {**BASE, "tf": "4h", "stride": 2, "h_star": 2, "note": "4h, rebalance 2 barres (8 h)"},
    "A2-E14": {
        **BASE,
        "tf": "4h",
        "stride": 12,
        "h_star": 12,
        "d": 64,
        "heads": 4,
        "note": "4h, capacité ×2 (d=64, 4 têtes)",
    },
    "A2-E15": {**BASE, "tf": "4h", "stride": 12, "h_star": 12, "seed": 1, "note": "A2-E11 seed 1"},
    "A2-E16": {**BASE, "tf": "4h", "stride": 12, "h_star": 12, "seed": 2, "note": "A2-E11 seed 2"},
}
