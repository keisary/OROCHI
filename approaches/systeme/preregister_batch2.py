"""Pré-enregistrement des essais SYS (batch 2) — avant évaluation OOS.

Le batch 1 a montré : overlay = levier DD (E05 0.451→0.169 ; E03 carry 1.355/0.215) ;
gating seuils 4 états (vol×tendance) > HMM-2 ; plafond 0.05 écrase l'expert meta.
Le batch 2 isole les composants de l'overlay sur carry, teste carry-heavy, le gating
seuils-4 carry/momentum, la robustesse de convention (carry lag 2), et E11 sans throttle /
vol 20 % / plafond 0.15.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from socle.registry.trials import count_trials, preregister, verify_chain

from approaches.systeme.preregister import PROTO, _cfg, _ov

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"
TH4 = {"kind": "threshold", "n_states": 4, "thresh_mode": "rolling"}
HMM2 = {"kind": "hmm", "n_states": 2, "thresh_mode": "rolling"}


def batch2() -> list[dict]:
    carry = _cfg(["carry"], static_weights={"carry": 1.0})
    e11 = _cfg(["momentum", "carry", "reversal", "meta"], combo="learned", regime=TH4)
    return [
        {
            "id": "SYS-E14",
            "hypothese": ("H14 (ablation throttle DD sur carry): carry + overlay sans throttle DD "
                          "(VT 25% + plafond 5% + lissage 0.4) : Sharpe >= E03 (1.355) si le throttle "
                          "DD coutait du Sharpe ; maxDD a surveiller (< 0.25 requis)."),
            "config": _cfg(["carry"], static_weights={"carry": 1.0},
                           overlay=_ov(dd_soft=None, dd_hard=None)),
        },
        {
            "id": "SYS-E15",
            "hypothese": ("H15 (ablation lissage): carry + overlay sans lissage (alpha=1) : teste si "
                          "le lissage 0.4 apporte du Sharpe net via turnover (0.27->0.12) ou en coute."),
            "config": _cfg(["carry"], static_weights={"carry": 1.0}, overlay=_ov(smooth_alpha=None)),
        },
        {
            "id": "SYS-E16",
            "hypothese": ("H16 (ablation plafond): carry + overlay sans plafond |w_i| : le plafond 0.05 "
                          "mord sur les quintiles (0.056/nom) et reduit le gross ; Sharpe >= E03 ?"),
            "config": _cfg(["carry"], static_weights={"carry": 1.0}, overlay=_ov(max_weight=None)),
        },
        {
            "id": "SYS-E17",
            "hypothese": ("H17 (vol cible 20%): carry + overlay target_vol=0.20 : maxDD plus bas, "
                          "Sharpe >= E03 si le vol timing est informatif."),
            "config": _cfg(["carry"], static_weights={"carry": 1.0}, overlay=_ov(target_vol=0.20)),
        },
        {
            "id": "SYS-E18",
            "hypothese": ("H18 (vol cible 30%): carry + overlay target_vol=0.30 : plus de rendement, "
                          "maxDD < 0.25 et Sharpe >= E03 attendus si le ratio reste."),
            "config": _cfg(["carry"], static_weights={"carry": 1.0}, overlay=_ov(target_vol=0.30)),
        },
        {
            "id": "SYS-E19",
            "hypothese": ("H19 (statique carry-heavy): M 0.3 / C 0.6 / Meta 0.1 + overlay : battre E03 "
                          "en ajoutant un peu de momentum au carry."),
            "config": _cfg(["momentum", "carry", "meta"],
                           static_weights={"momentum": 0.3, "carry": 0.6, "meta": 0.1}),
        },
        {
            "id": "SYS-E20",
            "hypothese": ("H20 (statique M+C 25/75): momentum 0.25 + carry 0.75 + overlay : version "
                          "sans meta, plus diversifiee que carry seul."),
            "config": _cfg(["momentum", "carry"],
                           static_weights={"momentum": 0.25, "carry": 0.75}),
        },
        {
            "id": "SYS-E21",
            "hypothese": ("H21 (gating seuils-4 carry+momentum): le routing par regime (vol x tendance) "
                          "entre momentum et carry bat le melange statique E20 en Sharpe."),
            "config": _cfg(["momentum", "carry"], combo="learned", regime=TH4),
        },
        {
            "id": "SYS-E22",
            "hypothese": ("H22 (carry on/off par regime, seuils-4): gates estimes sur train ; carry "
                          "reduit en regime defavorable (gate partiel 0.3) ; bat carry+overlay E03."),
            "config": _cfg(["carry"], combo="learned", regime=TH4),
        },
        {
            "id": "SYS-E23",
            "hypothese": ("H23 (carry on/off par HMM-2): meme test avec le detecteur HMM gaussien 2 etats."),
            "config": _cfg(["carry"], combo="learned", regime=HMM2),
        },
        {
            "id": "SYS-E24",
            "hypothese": ("H24 (ablation reversal, seuils-4): E11 sans reversal (momentum, carry, meta) : "
                          ">= E11 (1.206) si reversal n'apportait rien."),
            "config": _cfg(["momentum", "carry", "meta"], combo="learned", regime=TH4),
        },
        {
            "id": "SYS-E25",
            "hypothese": ("H25 (convention funding): carry lag=2 (signal funding <= t-2) + overlay : "
                          "teste la robustesse de l'edge carry a la convention de facturation f_t."),
            "config": _cfg(["carry"], static_weights={"carry": 1.0}, carry_lag=2),
        },
        {
            "id": "SYS-E26",
            "hypothese": ("H26 (E11 sans throttle DD): gating seuils-4 4 experts, overlay VT+plafond+lissage "
                          "sans throttle : >= E11 en Sharpe, maxDD < 0.25 ?"),
            "config": _cfg(["momentum", "carry", "reversal", "meta"], combo="learned", regime=TH4,
                           overlay=_ov(dd_soft=None, dd_hard=None)),
        },
        {
            "id": "SYS-E27",
            "hypothese": ("H27 (E11 vol cible 20%): gating seuils-4, target_vol=0.20 : reduit le maxDD "
                          "et peut ameliorer le Sharpe via le vol timing."),
            "config": _cfg(["momentum", "carry", "reversal", "meta"], combo="learned", regime=TH4,
                           overlay=_ov(target_vol=0.20)),
        },
        {
            "id": "SYS-E28",
            "hypothese": ("H28 (plafond 0.15, E11): relache le plafond |w_i| a 0.15 pour que l'expert "
                          "meta (concentre) contribue vraiment ; teste si meta ajoute du Sharpe."),
            "config": _cfg(["momentum", "carry", "reversal", "meta"], combo="learned", regime=TH4,
                           overlay=_ov(max_weight=0.15)),
        },
    ]


def main() -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for e in batch2():
        entry = {
            "id": e["id"],
            "hypothese": e["hypothese"],
            "features": ("experts: momentum(sign ret30), carry(funding 7j lag1 quintiles 20%), "
                         "reversal(-sign ret5), meta(A4 LGBM 11 features triple-barriere H=14 k=1.5 p>0.55); "
                         "regime: seuils vol(20j vs mediane 365j) x tendance(somme 20j) 4 etats ou HMM gaussien 2 etats"),
            "modele": ("composite dollar-neutre: gating regime (fit train seul, Sharpe net positif par etat, "
                       "shrink 0.3) -> experts -> overlay vol target 25% + throttle DD 8/16% + plafond 5% + lissage 0.4"),
            "metrique": "sharpe_net_oos",
            "seuil": 0.8,
            "protocole": PROTO,
            "date_utc": ts,
            "config": e["config"],
        }
        preregister(TRIALS_PATH, entry)
    assert verify_chain(TRIALS_PATH)
    print(f"batch2 enregistre : n_trials={count_trials(TRIALS_PATH)} chain_ok={verify_chain(TRIALS_PATH)}")


if __name__ == "__main__":
    main()
