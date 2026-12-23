"""Pre-enregistrement des essais A2 v2.1 (batch 3) — a lancer AVANT toute evaluation.

Ajoute A2-E33..A2-E40 (raffinements de risque pre-specifies autour de A2-E19 :
quintiles 30 %, lag 0, listings >= 90 j) a ``trials.jsonl``. Idempotent.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402

TRIALS_PATH = ROOT / "approaches" / "a2_porteur" / "trials.jsonl"
DATE_UTC = "2026-12-23T03:35:00Z"

_BASE = {
    "univers": "top50 volume quote median 30j, hist>=30j",
    "proto": "walk-forward purge train365/test90/embargo7 ; OOS=union test",
    "cout": "taker5bps+slippage1bp sur turnover ; funding realiste f_{t+1} facture",
    "holdout": "exclu (ts <= 2026-05-31)",
    "funding_convention": "next",
    "scheme": "quantile",
    "quantile": 0.3,
    "rebal": 1,
    "window": 7,
    "lag_funding": 0,
    "min_age": 90,
}


def _p(**kw) -> dict:
    p = dict(_BASE)
    p.update(kw)
    return p


TRIALS: list[tuple] = [
    ("A2-E33", "risque-primaire",
     "Variante principale v2.1 : E19 (q30%, lag 0, age 90) + vol targeting 15 % ; E19 manque maxDD<0.25 de 8 bps (0.2508), la cible 15 % doit ramener le DD sous le seuil sans degrader le Sharpe.",
     "funding lisse 7j (lag 0) + min_age 90 + q0.3 + vol_target 0.15",
     _p(vol_target=0.15)),
    ("A2-E34", "risque",
     "E19 + vol targeting 20 %.",
     "funding lisse 7j (lag 0) + min_age 90 + q0.3 + vol_target 0.20",
     _p(vol_target=0.20)),
    ("A2-E35", "turnover",
     "E19 + bande de no-trade 10 % (entree 30 %, sortie 40 %) : moins de frais, moins de turnover.",
     "funding lisse 7j (lag 0) + min_age 90 + q0.3 + band 0.10",
     _p(band=0.10)),
    ("A2-E36", "risque+turnover",
     "E19 + vol targeting 15 % + bande de no-trade 10 %.",
     "funding lisse 7j (lag 0) + min_age 90 + q0.3 + band 0.10 + vol_target 0.15",
     _p(band=0.10, vol_target=0.15)),
    ("A2-E37", "squeeze",
     "E19 + filtre squeeze |r7| > 50 %.",
     "funding lisse 7j (lag 0) + min_age 90 + q0.3 + squeeze_cap 0.5",
     _p(squeeze_cap=0.5, squeeze_lookback=7)),
    ("A2-E38", "ponderation",
     "E19 + ponderation inverse-vol intra-jambe (q0.3, 15 noms par jambe).",
     "funding lisse 7j (lag 0) + min_age 90 + q0.3 + invvol (vol30)",
     _p(invvol=True)),
    ("A2-E39", "breadth",
     "E19 elargi a 40 % par jambe (20 noms) : diversification maximale du risque idiosyncratique.",
     "funding lisse 7j (lag 0) + min_age 90 + q0.4",
     _p(quantile=0.4)),
    ("A2-E40", "risque",
     "E19 + vol targeting 10 % (borne basse de la famille vol targeting de la variante principale).",
     "funding lisse 7j (lag 0) + min_age 90 + q0.3 + vol_target 0.10",
     _p(vol_target=0.10)),
]


def main() -> int:
    existing = {e["id"] for e in load_chain(TRIALS_PATH).get("entries", [])}
    added = 0
    for eid, famille, hyp, feats, params in TRIALS:
        if eid in existing:
            continue
        preregister(TRIALS_PATH, {
            "id": eid, "hypothese": hyp, "features": feats,
            "modele": "regles cross-sectionnelles + overlay risque (parametres pre-enregistres)",
            "metrique": "sharpe_net_oos", "seuil": 0.8, "date_utc": DATE_UTC,
            "famille": famille, "phase": "deep", "params": params,
        })
        added += 1
    ok = verify_chain(TRIALS_PATH)
    print(f"{added} essais ajoutes ; total={count_trials(TRIALS_PATH)} ; chaine valide: {ok}")
    if not ok:
        raise SystemExit("chaine de hash invalide")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
