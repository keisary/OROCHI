"""Pré-enregistrement des essais SYS (batch 1) — à lancer AVANT toute évaluation OOS.

Chaque entrée porte sa configuration complète (rejouable par run.py). Le fichier
`trials.jsonl` est une chaîne SHA-256 (`socle.registry.trials`).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from socle.registry.trials import count_trials, preregister, verify_chain

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"

BASE_OV = {
    "target_vol": 0.25, "vol_window": 30, "vol_min_periods": 15, "vol_floor": 0.05,
    "k_max": 1.0, "dd_soft": 0.08, "dd_hard": 0.16, "dd_floor": 0.25,
    "max_weight": 0.05, "smooth_alpha": 0.4, "start_idx": 365,
}
PROTO = ("dev <= 2026-05-31 (hold-out 2026-06-01+ interdit); univers top50 quote_vol median 30j, "
         "hist>=30j (regle S0); couts 5+1 bps sur turnover + funding; walk-forward purge "
         "train365/test90/embargo7 (OOS 2086 j, 2020-09-14 -> 2026-05-31); "
         "overlay: vol target 25% (rolling 30j, decale 1j), throttle DD 8/16% plancher 0.25, "
         "plafond |w_i|<=0.05, lissage alpha=0.4, k_max=1.0; gating: fit train seul, "
         "allocation = Sharpe net positif par etat, shrink 0.3 vers pooled; "
         "DSR sur n_trials cumule (47 v0 + essais SYS)")


def _ov(**over) -> dict:
    d = dict(BASE_OV)
    d.update(over)
    return d


def _cfg(experts, *, combo="static", static_weights=None, overlay="default",
         regime=None, gating=None, **extra) -> dict:
    c = {
        "experts": list(experts),
        "combo": combo,
        "regime": regime or {"kind": "hmm", "n_states": 2, "thresh_mode": "rolling"},
        "gating": gating or {"shrink": 0.3, "min_days": 20, "allow_cash": True},
        "overlay": _ov() if overlay == "default" else overlay,
    }
    if static_weights is not None:
        c["static_weights"] = dict(static_weights)
    c.update(extra)
    return c


def batch1() -> list[dict]:
    return [
        {
            "id": "SYS-E01",
            "hypothese": ("H1: l'overlay de risque (vol target 25%, throttle DD 8/16%, plafond 5%, "
                          "lissage a=0.4) applique a tsmom_30 ramene maxDD < 0.25 et garde Sharpe >= 0.74 "
                          "(maximum drawdown = levier n°1 identifie par la litterature)."),
            "config": _cfg(["momentum"], static_weights={"momentum": 1.0}),
        },
        {
            "id": "SYS-E02",
            "hypothese": ("H2 (ablation throttle DD): sans throttle de drawdown (VT 25% + plafond + "
                          "lissage seuls), le maxDD reste >= celui de SYS-E01 ; isole la contribution du cap DD."),
            "config": _cfg(["momentum"], static_weights={"momentum": 1.0},
                           overlay=_ov(dd_soft=None, dd_hard=None)),
        },
        {
            "id": "SYS-E03",
            "hypothese": ("H3: l'overlay rend le carry (A2-E08 quintiles 20% 7j lag1) presentable : "
                          "maxDD < 0.25, Sharpe >= 0.8 conserve (A2-E08 brut 1.068 / DD 0.520)."),
            "config": _cfg(["carry"], static_weights={"carry": 1.0}),
        },
        {
            "id": "SYS-E04",
            "hypothese": ("H4: l'overlay + lissage rendent le meta-filtre (A4-E01 p>0.55) presentable : "
                          "maxDD < 0.25, Sharpe >= 0.8, x2 >= 0.8 (A4 brut DD 0.725 / x2 0.781)."),
            "config": _cfg(["meta"], static_weights={"meta": 1.0}),
        },
        {
            "id": "SYS-E05",
            "hypothese": ("H5: composite statique 3 experts (momentum 0.4 / carry 0.2 / meta 0.4, sans "
                          "reversal) + overlay : Sharpe >= 0.9, maxDD < 0.25, x2 >= 0.8, turnover <= 1."),
            "config": _cfg(["momentum", "carry", "meta"],
                           static_weights={"momentum": 0.4, "carry": 0.2, "meta": 0.4}),
        },
        {
            "id": "SYS-E06",
            "hypothese": ("H6: variante plus momentum (0.5 / 0.25 / 0.25) : meilleur x2 (turnover plus bas) "
                          "que E05, Sharpe >= 0.85."),
            "config": _cfg(["momentum", "carry", "meta"],
                           static_weights={"momentum": 0.5, "carry": 0.25, "meta": 0.25}),
        },
        {
            "id": "SYS-E07",
            "hypothese": ("H7 (ablation sans meta ni reversal): momentum 0.5 + carry 0.5 + overlay ; "
                          "teste si le meta-filtre apporte du Sharpe au-dela de M+C."),
            "config": _cfg(["momentum", "carry"],
                           static_weights={"momentum": 0.5, "carry": 0.5}),
        },
        {
            "id": "SYS-E08",
            "hypothese": ("H8 (H-MoE HMM): gating 2 etats HMM (fit train seul, filtre forward) sur les 4 "
                          "experts, gates = Sharpe net positif par etat shrink 0.3 : bat le statique E05 "
                          "en Sharpe et/ou reduit le maxDD."),
            "config": _cfg(["momentum", "carry", "reversal", "meta"], combo="learned",
                           regime={"kind": "hmm", "n_states": 2, "thresh_mode": "rolling"}),
        },
        {
            "id": "SYS-E09",
            "hypothese": ("H9 (gating seuils vol): variante robuste sans EM — regime = vol 20j du marche vs "
                          "mediane 365j (causale), 2 etats ; doit faire aussi bien que HMM E08."),
            "config": _cfg(["momentum", "carry", "reversal", "meta"], combo="learned",
                           regime={"kind": "threshold", "n_states": 2, "thresh_mode": "rolling"}),
        },
        {
            "id": "SYS-E10",
            "hypothese": ("H10 (ablation reversal): gating HMM 2 etats sans l'expert reversal "
                          "(momentum+carry+meta) : >= E08 si reversal ne sert pas."),
            "config": _cfg(["momentum", "carry", "meta"], combo="learned",
                           regime={"kind": "hmm", "n_states": 2, "thresh_mode": "rolling"}),
        },
        {
            "id": "SYS-E11",
            "hypothese": ("H11 (gating 4 etats vol x tendance): seuils vol(20j vs mediane 365j) x tendance "
                          "(somme 20j) ; etats plus fins doivent mieux router en stress."),
            "config": _cfg(["momentum", "carry", "reversal", "meta"], combo="learned",
                           regime={"kind": "threshold", "n_states": 4, "thresh_mode": "rolling"}),
        },
        {
            "id": "SYS-E12",
            "hypothese": ("H12 (momentum risk-parity): expert momentum inverse-vol (signe ret30 / vol30) au "
                          "lieu du signe pur, dans le gating HMM : ameliore le Sharpe (Barroso-Santa-Clara)."),
            "config": _cfg(["momentum", "carry", "reversal", "meta"], combo="learned",
                           regime={"kind": "hmm", "n_states": 2, "thresh_mode": "rolling"},
                           mom_vol_scaled=True),
        },
        {
            "id": "SYS-E13",
            "hypothese": ("H13 (ablation overlay): composite statique E05 SANS overlay — attendu maxDD >> 0.25 ; "
                          "mesure l'apport du bloc risque."),
            "config": _cfg(["momentum", "carry", "meta"],
                           static_weights={"momentum": 0.4, "carry": 0.2, "meta": 0.4}, overlay=None),
        },
    ]


def register_batch(entries: list[dict]) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for e in entries:
        entry = {
            "id": e["id"],
            "hypothese": e["hypothese"],
            "features": ("experts: momentum(sign ret30), carry(funding 7j lag1 quintiles 20%), "
                         "reversal(-sign ret5), meta(A4 LGBM 11 features triple-barriere H=14 k=1.5 p>0.55); "
                         "regime: [mret, log mvol20] HMM gaussien 2 etats EM ou seuils vol/tendance"),
            "modele": ("composite dollar-neutre |w|=1: gating regime (HMM filtrage forward fit train seul / "
                       "seuils) -> experts -> overlay vol target 25% + throttle DD 8/16% + plafond 5% + lissage 0.4"),
            "metrique": "sharpe_net_oos",
            "seuil": 0.8,
            "protocole": PROTO,
            "date_utc": ts,
            "config": e["config"],
        }
        preregister(TRIALS_PATH, entry)
    assert verify_chain(TRIALS_PATH)
    print(f"batch1 enregistre : n_trials={count_trials(TRIALS_PATH)} chain_ok={verify_chain(TRIALS_PATH)}")


if __name__ == "__main__":
    register_batch(batch1())
