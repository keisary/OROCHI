"""Pré-enregistrement des essais SYS (batch 3) — avant évaluation OOS.

Après batch 2 : meilleur = E20 statique M0.25/C0.75 + overlay (1.508, t 3.60, DD 0.197,
x2 1.368, 3/3 sous-périodes positives) ; E24 gating seuils-4 M+C+Meta 1.457 (DD 0.191,
sous-périodes [2.53, 1.20, 0.35] plus équilibrées) ; E28 cap 0.15 1.409.
Le batch 3 teste : vol cible 30 %, throttle plus lâche, lissage 0.3, plateau M/C (20/80,
35/65), concentration carry (quantile 15 %), E24 en vol 30 %, et l'ablation overlay de E20.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from socle.registry.trials import count_trials, preregister, verify_chain

from approaches.systeme.preregister import PROTO, _cfg, _ov

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"
TH4 = {"kind": "threshold", "n_states": 4, "thresh_mode": "rolling"}


def _mc(m: float, c: float) -> dict:
    return _cfg(["momentum", "carry"], static_weights={"momentum": m, "carry": c})


def batch3() -> list[dict]:
    return [
        {
            "id": "SYS-E29",
            "hypothese": ("H29: E20 (M.25/C.75 + overlay) avec target_vol=0.30 : gagne ~0.04 de Sharpe "
                          "(comme carry E03->E18) ; maxDD < 0.25 attendu."),
            "config": _cfg(["momentum", "carry"], static_weights={"momentum": 0.25, "carry": 0.75},
                           overlay=_ov(target_vol=0.30)),
        },
        {
            "id": "SYS-E30",
            "hypothese": ("H30 (throttle plus lache): E20 avec dd_soft=0.10, dd_hard=0.20 (plancher 0.25) : "
                          "moins de whipsaw, Sharpe >= E20, maxDD < 0.25 ?"),
            "config": _cfg(["momentum", "carry"], static_weights={"momentum": 0.25, "carry": 0.75},
                           overlay=_ov(dd_soft=0.10, dd_hard=0.20)),
        },
        {
            "id": "SYS-E31",
            "hypothese": ("H31 (lissage 0.3): E20 avec smooth_alpha=0.3 (turnover plus bas, lag plus fort) : "
                          "Sharpe >= E20 si les frais dominent le lag."),
            "config": _cfg(["momentum", "carry"], static_weights={"momentum": 0.25, "carry": 0.75},
                           overlay=_ov(smooth_alpha=0.3)),
        },
        {
            "id": "SYS-E32",
            "hypothese": ("H32 (plateau M/C 20/80): M0.20/C0.80 + overlay : teste si E20 est un pic isole "
                          "ou un plateau (robustesse des poids)."),
            "config": _mc(0.20, 0.80),
        },
        {
            "id": "SYS-E33",
            "hypothese": ("H33 (plateau M/C 35/65): M0.35/C0.65 + overlay : autre point du plateau."),
            "config": _mc(0.35, 0.65),
        },
        {
            "id": "SYS-E34",
            "hypothese": ("H34 (concentration carry q=15%): carry quintiles 15 % (plus concentre) dans "
                          "M.25/C.75 + overlay : Sharpe >= E20 ?"),
            "config": _cfg(["momentum", "carry"], static_weights={"momentum": 0.25, "carry": 0.75},
                           carry_quantile=0.15),
        },
        {
            "id": "SYS-E35",
            "hypothese": ("H35 (E24 vol 30%): gating seuils-4 M+C+Meta, target_vol=0.30 : E24 (1.457) "
                          "gagne du Sharpe avec une vol cible plus haute, DD < 0.25 ?"),
            "config": _cfg(["momentum", "carry", "meta"], combo="learned", regime=TH4,
                           overlay=_ov(target_vol=0.30)),
        },
        {
            "id": "SYS-E36",
            "hypothese": ("H36 (ablation overlay E20): M0.25/C0.75 SANS overlay : attendu maxDD >> 0.25 ; "
                          "mesure l'apport du bloc risque sur le meilleur melange."),
            "config": _cfg(["momentum", "carry"], static_weights={"momentum": 0.25, "carry": 0.75},
                           overlay=None),
        },
    ]


def main() -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for e in batch3():
        entry = {
            "id": e["id"],
            "hypothese": e["hypothese"],
            "features": ("experts: momentum(sign ret30), carry(funding 7j lag1 quintiles 20%), "
                         "meta(A4 LGBM 11 features triple-barriere H=14 k=1.5 p>0.55); "
                         "regime: seuils vol(20j vs mediane 365j) x tendance(somme 20j) 4 etats"),
            "modele": ("composite dollar-neutre: gating regime (fit train seul, Sharpe net positif par etat, "
                       "shrink 0.3) ou statique -> experts -> overlay vol target 25% + throttle DD 8/16% "
                       "+ plafond 5% + lissage 0.4"),
            "metrique": "sharpe_net_oos",
            "seuil": 0.8,
            "protocole": PROTO,
            "date_utc": ts,
            "config": e["config"],
        }
        preregister(TRIALS_PATH, entry)
    assert verify_chain(TRIALS_PATH)
    print(f"batch3 enregistre : n_trials={count_trials(TRIALS_PATH)} chain_ok={verify_chain(TRIALS_PATH)}")


if __name__ == "__main__":
    main()
