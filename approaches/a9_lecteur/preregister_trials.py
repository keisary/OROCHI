#!/usr/bin/env python
"""Pré-enregistrement des essais A9 (à lancer une seule fois, avant toute évaluation).

Le fichier trials.jsonl est une chaîne de hachage : ne jamais éditer à la main.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.registry.trials import count_trials, preregister  # noqa: E402

PATH = ROOT / "approaches/a9_lecteur/trials.jsonl"

ENTRIES = [
    {
        "id": "A9-E01",
        "role": "primary",
        "hypothese": (
            "Un sentiment global (Fear & Greed) lissé 7 j et normalisé sur 365 j "
            "positif (z>0) précède un régime risk-on : panier long-only top-50 éligible "
            "bat equal_weight et tsmom_30 en OOS développement."
        ),
        "features": (
            "FNG brut 0-100 -> score (v-50)/50 ; moyenne glissante 7 j ; z-score "
            "rolling 365 j (min 180) ; décalage strict 1 jour (valeur horodatée < date de barre)"
        ),
        "modele": (
            "règle régime long-only : poids +1/N sur les top-50 éligibles si z>0, "
            "cash sinon ; renormalisation |w|=1 ; aucun réentraînement"
        ),
        "metrique": "sharpe_net_oos",
        "seuil": 0.8,
        "date_utc": "2026-12-22T02:11:57Z",
    },
    {
        "id": "A9-E02",
        "role": "secondary",
        "hypothese": (
            "Le même z-score de sentiment signe le marché : long quand z>0, short quand "
            "z<0, améliore le Sharpe net par rapport au long-only."
        ),
        "features": "identiques A9-E01 (FNG lissé 7 j, z-score 365 j, lag 1 j)",
        "modele": "règle régime long/short : +1/N si z>0, -1/N si z<0, cash sinon",
        "metrique": "sharpe_net_oos",
        "seuil": 0.8,
        "date_utc": "2026-12-22T02:11:57Z",
    },
    {
        "id": "A9-E03",
        "role": "secondary",
        "hypothese": (
            "Lecture contrarienne classique du Fear & Greed brut : achat en peur extrême "
            "(<25), vente en avidité extrême (>75), bat le long-only."
        ),
        "features": "niveau brut FNG (0-100), décalage strict 1 jour",
        "modele": "règle contrarienne : +1/N si FNG<25, -1/N si FNG>75, cash sinon",
        "metrique": "sharpe_net_oos",
        "seuil": 0.8,
        "date_utc": "2026-12-22T02:11:57Z",
    },
    {
        "id": "A9-E04",
        "role": "secondary",
        "hypothese": (
            "Un modèle logistique walk-forward sur les features FNG (niveau, lissé, z, "
            "delta 7 j) prédit le signe du rendement du panier top-50 et produit un "
            "timing long/short supérieur aux règles fixes."
        ),
        "features": "fng_score, fng_smooth, fng_z, fng_delta7 (lag 1 j)",
        "modele": (
            "LogisticRegression (StandardScaler, alpha=1, lbfgs), entraînement par fold "
            "train 365 / embargo 7 / test 90, labels = signe rendement panier t->t+1, "
            "seuils p>=0.55 long / p<=0.45 short, sinon cash"
        ),
        "metrique": "sharpe_net_oos",
        "seuil": 0.8,
        "date_utc": "2026-12-22T02:11:57Z",
    },
]

if __name__ == "__main__":
    if count_trials(PATH) > 0:
        raise SystemExit(f"{PATH} contient déjà des essais : pré-enregistrement refusé")
    for entry in ENTRIES:
        h = preregister(PATH, entry)
        print(f"{entry['id']} -> {h[:16]}...")
    print(f"{count_trials(PATH)} essais pré-enregistrés dans {PATH}")
