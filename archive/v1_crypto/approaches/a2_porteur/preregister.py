"""Pre-enregistrement des essais A2 — a lancer AVANT toute evaluation.

Chaque essai (variante) est ecrit dans ``approaches/a2_porteur/trials.jsonl`` avec
la chaine de hash du socle (``socle.registry.trials.preregister``). Le script est
idempotent : si le fichier contient deja des essais, il n'ajoute rien.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402

TRIALS_PATH = ROOT / "approaches" / "a2_porteur" / "trials.jsonl"
DATE_UTC = "2026-12-22T02:00:00Z"

_COMMON = {"univers": "top50 volume quote median 30j, hist>=30j",
           "proto": "walk-forward purge train365/test90/embargo7 ; OOS=union test",
           "cout": "taker5bps+slippage1bp sur turnover ; funding journalier facture",
           "holdout": "exclu (ts <= 2026-05-31)", "lag_funding": 1}

TRIALS: list[dict] = [
    {"id": "A2-E01", "famille": "base",
     "hypothese": "z cross-section du funding moyen 7j (retarde 1j), poids -z dollar-neutres, rebalance quotidienne, ameliore carry_7 (S0: 0.24).",
     "params": {"window": 7, "scheme": "z", "rebal": 1}},
    {"id": "A2-E02", "famille": "lissage",
     "hypothese": "un lissage court (3j) capture le carry plus reactivement que 7j.",
     "params": {"window": 3, "scheme": "z", "rebal": 1}},
    {"id": "A2-E03", "famille": "lissage",
     "hypothese": "un lissage 14j reduit le bruit du funding et le turnover.",
     "params": {"window": 14, "scheme": "z", "rebal": 1}},
    {"id": "A2-E04", "famille": "lissage",
     "hypothese": "un lissage 30j capture le regime de financement persistant.",
     "params": {"window": 30, "scheme": "z", "rebal": 1}},
    {"id": "A2-E05", "famille": "seuil",
     "hypothese": "ne trader que les |z|>1 (poids 0 sinon) concentre le book sur les extremes.",
     "params": {"window": 7, "scheme": "z", "rebal": 1, "threshold": 1.0}},
    {"id": "A2-E06", "famille": "neutralite",
     "hypothese": "residualiser le funding sur le momentum 30j retire l'exposition momentum et isole le carry.",
     "params": {"window": 7, "scheme": "z", "rebal": 1, "residualize": True}},
    {"id": "A2-E07", "famille": "ponderation",
     "hypothese": "w proportionnel a -z/vol30 (poids inverse a la vol) reduit le risque des noms agites.",
     "params": {"window": 7, "scheme": "z_vol", "rebal": 1}},
    {"id": "A2-E08", "famille": "ponderation",
     "hypothese": "long/short des quintiles extremes du z (top/bottom 20%), equiponderes, pour borner le book et les frais.",
     "params": {"window": 7, "scheme": "quantile", "quantile": 0.2, "rebal": 1}},
    {"id": "A2-E09", "famille": "rebalance",
     "hypothese": "rebalancer tous les 2 jours baisse le turnover sans perdre le signal.",
     "params": {"window": 7, "scheme": "z", "rebal": 2}},
    {"id": "A2-E10", "famille": "rebalance",
     "hypothese": "rebalancer tous les 5 jours baisse fortement le turnover.",
     "params": {"window": 7, "scheme": "z", "rebal": 5}},
    {"id": "A2-E11", "famille": "exclusion",
     "hypothese": "exclure le funding extreme (|f|>0.3%/j, squeeze) et winsoriser nettoie le signal.",
     "params": {"window": 7, "scheme": "z", "rebal": 1, "exclude_abs": 0.003}},
    {"id": "A2-E12", "famille": "combinaison-primaire",
     "hypothese": "variante raffinee principale : lissage 14j + seuil |z|>1 + w~-z/vol30 + rebalance 2j + exclusion >0.3%/j.",
     "params": {"window": 14, "scheme": "z_vol", "rebal": 2, "threshold": 1.0, "exclude_abs": 0.003}},
    {"id": "A2-E13", "famille": "combinaison",
     "hypothese": "variante defensible a faible turnover : lissage 30j residualise sur mom30 + w~-z/vol30 + rebalance 5j + exclusion >0.3%/j.",
     "params": {"window": 30, "scheme": "z_vol", "rebal": 5, "residualize": True, "exclude_abs": 0.003}},
    {"id": "A2-E14", "famille": "combinaison",
     "hypothese": "variante bornee : seuil |z|>1 + quintiles top/bottom 20% + rebalance 5j + exclusion >0.3%/j.",
     "params": {"window": 7, "scheme": "quantile", "quantile": 0.2, "rebal": 5,
                "threshold": 1.0, "exclude_abs": 0.003}},
]


def _entry(t: dict) -> dict:
    p = dict(_COMMON)
    p.update(t["params"])
    return {"id": t["id"], "hypothese": t["hypothese"],
            "features": f"funding lisse {p['window']}j (lag 1) + {t['famille']}",
            "modele": "regles cross-sectionnelles (0 parametre ajuste)",
            "metrique": "sharpe_net_oos", "seuil": 0.8,
            "date_utc": DATE_UTC, "famille": t["famille"], "params": p}


def main() -> int:
    existing = load_chain(TRIALS_PATH).get("entries", [])
    if existing:
        print(f"trials.jsonl deja present : {count_trials(TRIALS_PATH)} essais (aucun ajout)")
        print("chaine valide :", verify_chain(TRIALS_PATH))
        return 0
    for t in TRIALS:
        preregister(TRIALS_PATH, _entry(t))
    ok = verify_chain(TRIALS_PATH)
    print(f"{count_trials(TRIALS_PATH)} essais pre-enregistres -> {TRIALS_PATH} ; chaine valide: {ok}")
    if not ok:
        raise SystemExit("chaine de hash invalide")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
