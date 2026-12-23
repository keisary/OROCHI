#!/usr/bin/env python
"""Pré-enregistre le slate d'essais A7 dans trials.jsonl (chaîne SHA-256 du socle).

À exécuter AVANT toute évaluation OOS. Chaque essai (échec inclus) est une entrée.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402

TRIALS_PATH = Path(__file__).resolve().parent / "trials.jsonl"

FEATURES = (
    "6 features noeud z-scorees cross-sectionnellement par date: ret_1, ret_5, ret_30, "
    "vol_30 (std rendements 30j), funding_7 (moyenne 7j z-scoree), log quote_volume (z). "
    "Univers top-50 volume quote median 30j, historique >= 30j, poids |w|=1 renormalises."
)
MODEL_GCN = (
    "GCN torch maison (sans torch_geometric): H1=relu(Ahat X W1), H2=Ahat H1 W2, tete lineaire; "
    "Ahat=D^-1/2(A+I)D^-1/2; A=top-k correlations positives 30j symetrise (sans diagonale). "
    "Cible=fwd_ret_7 z-score cross-sectionnel (clip +-3); walk-forward purge train 365/test 90/"
    "embargo 7; 7 derniers jours du train purges (horizon cible); 30 epochs AdamW lr 1e-3 wd 1e-3, "
    "batch 64 graphes, seed 42; couts taker 5bps + slippage 1bp + funding; hold-out >=2026-06-01 exclu."
)
MODEL_MLP = (
    "Controle apparie sans graphe (meme profondeur 2, largeur 32, memes features/cible/split/seed/"
    "epochs, meme nombre de parametres); le graphe est ignore (adj=None)."
)

ENTRIES = [
    {
        "id": "A7-E01",
        "role": "primary",
        "hypothese": "H1: un GCN 2 couches (k=5, 32 unites) sur graphe de correlations roulantes 30j "
                     "extrait des spillovers cross-asset et obtient un Sharpe net OOS >= 0.8, bat "
                     "tsmom_30 et bat le MLP apparie sans graphe.",
        "features": FEATURES,
        "modele": MODEL_GCN + " Config E01: k=5, hidden=32, layers=2, portefeuille poids continus "
                              "demeanes normalises |w|=1 (dollar-neutre).",
        "metrique": "sharpe_net_oos", "seuil": 0.8,
    },
    {
        "id": "A7-E02",
        "role": "control_mlp",
        "hypothese": "Controle: sans graphe, le MLP apparie doit faire <= GCN si le graphe apporte "
                     "de l'information (H1); s'il fait mieux, le verdict A7 est negatif.",
        "features": FEATURES,
        "modele": MODEL_MLP + " Config E02: portefeuille poids continus demeanes normalises |w|=1.",
        "metrique": "sharpe_net_oos", "seuil": 0.8,
    },
    {
        "id": "A7-E03",
        "role": "variant_k10",
        "hypothese": "Variante densite: k=10 voisins par noeud (au lieu de 5) ameliore le GCN.",
        "features": FEATURES,
        "modele": MODEL_GCN + " Config E03: k=10, hidden=32, layers=2, poids continus |w|=1.",
        "metrique": "sharpe_net_oos", "seuil": 0.8,
    },
    {
        "id": "A7-E04",
        "role": "variant_top10",
        "hypothese": "Variante portefeuille: long top-10 / short bottom-10 equiponderes (±0.05, |w|=1) "
                     "au lieu des poids continus.",
        "features": FEATURES,
        "modele": MODEL_GCN + " Config E04: k=5, hidden=32, layers=2, portefeuille top-10/bottom-10.",
        "metrique": "sharpe_net_oos", "seuil": 0.8,
    },
]


def main() -> int:
    existing = {e.get("id") for e in load_chain(TRIALS_PATH).get("entries", [])}
    for e in ENTRIES:
        if e["id"] in existing:
            print(f"deja pre-enregistre: {e['id']}")
            continue
        entry = dict(e)
        entry["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        h = preregister(TRIALS_PATH, entry)
        print(f"pre-enregistre {e['id']} hash={h[:12]}...")
    print("n_trials =", count_trials(TRIALS_PATH), "| chain_ok =", verify_chain(TRIALS_PATH))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
