"""Pré-enregistre les 23 essais DUKA1H dans trials.jsonl AVANT toute évaluation.

Usage : python -m approaches.duka1h.preregister_all
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.registry.trials import count_trials, preregister, verify_chain  # noqa: E402

TRIALS_PATH = Path(__file__).resolve().parent / "trials.jsonl"
METRIC = "sharpe_net_dev"
SEUIL = 0.8

TRIALS = [
    # ---- baselines ----
    dict(id="E01", hypothese="Baseline buy&hold USA500 : la prime actions est le point de comparaison.",
         features="close_1h", modele="long 1.0 continu, un seul aller", params={"symbol": "USA500.IDXUSD"}),
    dict(id="E02", hypothese="Baseline TSMOM 12m daily sur 14 indices (MOP 2012) : le trend lent est-il positif en DEV ?",
         features="rendement 252 ancres", modele="signe/n_actifs, rebalancement quotidien a l'ancre",
         params={"universe": "idx14", "lookback_anchors": 252}),
    dict(id="E03", hypothese="Baseline TSMOM 12m daily sur 78 instruments tradables.",
         features="rendement 252 ancres", modele="signe/n_actifs, rebalancement quotidien a l'ancre",
         params={"universe": "all78", "lookback_anchors": 252}),
    # ---- H1 overnight ----
    dict(id="E04", hypothese="H1 overnight drift (Cliff-Cooper-Gulen 2008) : long panier indices US 16:00->09:00 ET, expo 1.0.",
         features="fenetre de seance ET", modele="poids overnight egal-pondere, expo 1.0",
         params={"basket": "us", "exposure": 1.0}),
    dict(id="E05", hypothese="H1 overnight drift, candidat principal a priori : meme signal a expo 0.5 (turnover <= 1.0/j).",
         features="fenetre de seance ET", modele="poids overnight egal-pondere, expo 0.5",
         params={"basket": "us", "exposure": 0.5}),
    dict(id="E06", hypothese="H1 overnight drift etendu aux 14 indices (fenetres locales), expo 0.5.",
         features="fenetres de seance locales", modele="poids overnight egal-pondere, expo 0.5",
         params={"basket": "idx14", "exposure": 0.5}),
    dict(id="E07", hypothese="H1 tug of war (Lou-Polk-Skouras 2019) : long overnight + short intraday panier US.",
         features="fenetre overnight / intraday ET", modele="long 1.0 overnight, short 1.0 intraday",
         params={"basket": "us", "exposure": 1.0}),
    dict(id="E08", hypothese="H1 overnight conditionnel : long la nuit seulement si l'intraday du jour est negatif (reversal).",
         features="signe du rendement intraday de la veille", modele="panier US, expo 0.5, filtre intraday<0",
         params={"basket": "us", "exposure": 0.5, "cond": "prev_intra_neg"}),
    dict(id="E09", hypothese="H1 overnight + filtre de tendance : long la nuit si close > SMA200 des ancres.",
         features="SMA200", modele="panier US, expo 0.5, filtre tendance",
         params={"basket": "us", "exposure": 0.5, "trend": 200}),
    dict(id="E10", hypothese="H1 + risk overlay : overnight 14 indices expo 0.5 avec vol targeting 10% (EWMA 0.94, cap 2x).",
         features="fenetres locales + EWMA vol", modele="vol targeting causal",
         params={"basket": "idx14", "exposure": 0.5, "vol_target": 0.10}),
    dict(id="E11", hypothese="H1 nested walk-forward : selection dans le train parmi E04/E05/E06/E09 (train 252 / test 63).",
         features="series nettes des 4 configs", modele="nested WF purged_splits, choix Sharpe train max",
         params={"configs": ["E04", "E05", "E06", "E09"], "train": 252, "test": 63}),
    # ---- H2 intraday momentum / sessions ----
    dict(id="E12", hypothese="H2 Gao et al. 2018 en 1h : signe du rendement 09:00-10:00 ET -> position 15:00-16:00 ET, panier US.",
         features="rendement premiere heure", modele="long/short derniere heure, expo 1.0",
         params={"basket": "us", "exposure": 1.0, "mode": "long_short"}),
    dict(id="E13", hypothese="H2 Gao long-only : long la derniere heure si premiere heure > 0.",
         features="rendement premiere heure", modele="long-only derniere heure, expo 1.0",
         params={"basket": "us", "exposure": 1.0, "mode": "long_only"}),
    dict(id="E14", hypothese="H2 session : momentum d'ouverture de Londres sur FX majeurs (06:00-08:00 -> 08:00-16:00 UTC).",
         features="rendement 06-08 UTC", modele="long/short session Londres, expo 1.0",
         params={"universe": "fx_majors", "exposure": 1.0}),
    dict(id="E15", hypothese="H2 session : momentum d'ouverture de NY sur FX majeurs (12:00-14:00 -> 14:00-20:00 UTC).",
         features="rendement 12-14 UTC", modele="long/short session NY, expo 1.0",
         params={"universe": "fx_majors", "exposure": 1.0}),
    # ---- H3 TSMOM intraday ----
    dict(id="E16", hypothese="H3 TSMOM intraday FX : signe du rendement 24 h, detention 24 h, 53 paires.",
         features="rendement 1 ancre", modele="signe/n_actifs, quotidien", params={"universe": "fx53", "lookback_anchors": 1}),
    dict(id="E17", hypothese="H3 TSMOM intraday FX : signe du rendement 120 h, detention 24 h.",
         features="rendement 5 ancres", modele="signe/n_actifs, quotidien", params={"universe": "fx53", "lookback_anchors": 5}),
    dict(id="E18", hypothese="H3 TSMOM indices : signe du rendement 120 h, detention 24 h.",
         features="rendement 5 ancres", modele="signe/n_actifs, quotidien", params={"universe": "idx14", "lookback_anchors": 5}),
    dict(id="E19", hypothese="H3 reversal court terme FX : -signe du rendement 24 h, detention 24 h.",
         features="rendement 1 ancre", modele="-signe/n_actifs, quotidien", params={"universe": "fx53", "lookback_anchors": 1}),
    # ---- H4 cross-section ----
    dict(id="E20", hypothese="H4 XSMOM indices 5 j : long top3 / short bottom3, rebalancement hebdo (5 ancres).",
         features="rendement 5 ancres", modele="top/bottom 3, poids 1/3", params={"universe": "idx14", "lookback_anchors": 5, "rebal": 5}),
    dict(id="E21", hypothese="H4 XSMOM FX 21 j : long top10 / short bottom10, rebalancement hebdo.",
         features="rendement 21 ancres", modele="top/bottom 10, poids 1/10", params={"universe": "fx53", "lookback_anchors": 21, "rebal": 5}),
    # ---- H5 autres ----
    dict(id="E22", hypothese="H5 short gap week-end FX majeurs (10 paires), -1/10 sur la 1re barre apres le week-end.",
         features="premiere barre du dimanche", modele="short 1 barre/semaine", params={"universe": "fx_majors", "exposure": 1.0}),
    dict(id="E23", hypothese="H5 overnight drift XAUUSD (fenetre ET 16:00->09:00), expo 1.0.",
         features="fenetre de seance ET", modele="long overnight, expo 1.0", params={"symbol": "XAUUSD", "exposure": 1.0}),
]


def main() -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for t in TRIALS:
        entry = {
            "id": t["id"],
            "hypothese": t["hypothese"],
            "features": t["features"],
            "modele": t["modele"],
            "params": t["params"],
            "metrique": METRIC,
            "seuil": SEUIL,
            "date_utc": now,
        }
        h = preregister(TRIALS_PATH, entry)
        print(t["id"], h[:12])
    print("n_trials chantier =", count_trials(TRIALS_PATH), "| chain ok =", verify_chain(TRIALS_PATH))


if __name__ == "__main__":
    main()
