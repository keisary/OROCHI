"""A4 ST-CGAT — configurations des expériences exploratoires (nuit 2026-12-25, hors registre)."""

from __future__ import annotations

BASE: dict = {
    "tf": "4h",
    "T": 24,
    "d": 32,
    "heads": 2,
    "layers": 2,
    "k": 3,
    "dropout": 0.1,
    "lr": 1e-3,
    "wd": 1e-4,
    "max_epochs": 25,
    "patience": 5,
    "seeds": 5,
    "inv_spread": True,
    "film": True,
    "loss": "ic",
    "drop_xag": False,
}

EXPERIMENTS: dict[str, dict] = {
    "A4-E01": {**BASE, "h": 12, "loss": "ic", "note": "4h h=12 (48h), inv-spread, loss IC cross-section"},
    "A4-E02": {**BASE, "h": 12, "loss": "util", "note": "4h h=12, inv-spread, loss utilité nette (coût c_i|Δw_i|)"},
    "A4-E03": {**BASE, "h": 12, "loss": "ic", "drop_xag": True, "note": "comme E01 sans XAGUSD"},
    "A4-E04": {**BASE, "h": 30, "loss": "ic", "note": "4h h=30 (120h/5j), inv-spread, loss IC"},
    "A4-E05": {**BASE, "h": 60, "loss": "ic", "note": "4h h=60 (240h/10j), inv-spread, loss IC"},
    # innovations : remplies par l'agent (arch dans cfg['arch'])
    "A4-E06": {
        **BASE,
        "h": 12,
        "loss": "ic",
        "arch": "curl",
        "d": 16,
        "dropout": 0.2,
        "wd": 1e-3,
        "max_epochs": 15,
        "patience": 4,
        "note": "currency-factor (11 forces, score=fb-fq) + régularisation renforcée (d=16, dropout 0.2, wd 1e-3)",
    },
    "A4-E07": {
        **BASE,
        "h": 12,
        "loss": "ic",
        "arch": "curl",
        "d": 16,
        "dropout": 0.2,
        "wd": 1e-3,
        "max_epochs": 15,
        "patience": 4,
        "vol_scale": True,
        "note": "currency-factor + sizing risque (÷ vol réalisée 24 barres), module risque séparé",
    },
}


def hypotheses() -> dict[str, str]:
    return {
        "A4-E01": "Le refonte ST-CGAT (TCN + régime + CGAT) avec cible L1cs plancher σ, élagage colinéaire, "
        "pondération inverse au spread et loss IC doit obtenir un IC OOS > 0,01 et un Sharpe net > celui de "
        "A2-E11 (0,36) sur 4h h=12.",
        "A4-E02": "La loss d'utilité nette différentiable (Sharpe net avec coût par actif c_i|Δw_i|) aligne "
        "l'objectif d'entraînement sur la métrique cible : elle doit améliorer le net par rapport à E01 à IC "
        "comparable.",
        "A4-E03": "Sans XAGUSD, le net par unité d'IC doit être meilleur (XAGUSD consomme 46 % de brut en frais).",
        "A4-E04": "À h=30 (5 j), l'IC remonte (screening : ~0,03–0,04) et les frais par unité de temps baissent : "
        "le net doit être supérieur à h=12.",
        "A4-E05": "À h=60 (10 j), IC ≈ 0,035 (screening) et turnover encore 2× plus faible : test du régime "
        "multi-jours (mean-reversion/valuation).",
        "A4-E06": "Décomposition par devise (11 forces f_c, score_{b/q} = f_b − f_q) réduit le nombre de degrés de "
        "liberté et exploite la structure FX : IC ≥ celui de E01 et meilleur par seed.",
        "A4-E07": "Currency-factor sans XAGUSD : meilleur net que E06.",
    }
