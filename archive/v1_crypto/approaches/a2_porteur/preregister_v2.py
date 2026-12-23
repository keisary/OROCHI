"""Pre-enregistrement des essais A2 v2 (deep) — a lancer AVANT toute evaluation.

Ajoute les essais A2-E15..A2-E32 a ``approaches/a2_porteur/trials.jsonl`` (chaine de
hash du socle). Idempotent : n'ajoute que les ids absents. Les essais deep utilisent
la convention de funding realiste ``w_t . f_{t+1}`` ; le batch 3 (variantes/seeds,
ablations) sera pre-enregistre separement.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a2_porteur.src.nested import default_grid  # noqa: E402
from socle.registry.trials import count_trials, load_chain, preregister, verify_chain  # noqa: E402

TRIALS_PATH = ROOT / "approaches" / "a2_porteur" / "trials.jsonl"
DATE_UTC = "2026-12-23T03:05:00Z"

_BASE = {
    "univers": "top50 volume quote median 30j, hist>=30j",
    "proto": "walk-forward purge train365/test90/embargo7 ; OOS=union test",
    "cout": "taker5bps+slippage1bp sur turnover ; funding realiste f_{t+1} facture",
    "holdout": "exclu (ts <= 2026-05-31)",
    "funding_convention": "next",
    "scheme": "quantile",
    "quantile": 0.2,
    "rebal": 1,
    "window": 7,
    "lag_funding": 1,
    "min_age": 0,
}


def _p(**kw) -> dict:
    p = dict(_BASE)
    p.update(kw)
    return p


# (id, famille, hypothese, features, params)
TRIALS: list[tuple] = [
    ("A2-E15", "reference-realiste",
     "Reference deep : E08 (quintiles 20%, lissage 7j, lag 1) re-evalue en convention realiste f_{t+1} ; attendu ~0.93, DD ~0.54.",
     "funding lisse 7j (lag 1) + quintiles 20% ; facturation f_{t+1}",
     _p()),
    ("A2-E16", "signal-frais",
     "Lag 0 : le funding du jour t (connu a la cloture, dernier fixing 16:00 UTC) est causal si la facturation est f_{t+1} ; rafraichit le signal de 24h.",
     "funding lisse 7j (lag 0) + quintiles 20%",
     _p(lag_funding=0)),
    ("A2-E17", "age-listing",
     "Exclure les listings < 90 jours (9.1% des obs, -11.3% du P&L, squeezes MYX/WIF) coupe la queue sans casser le coupon de funding.",
     "funding lisse 7j (lag 1) + min_age 90 + quintiles 20%",
     _p(min_age=90)),
    ("A2-E18", "age+lag0",
     "Combiner signal frais (lag 0) et age >= 90 jours.",
     "funding lisse 7j (lag 0) + min_age 90 + quintiles 20%",
     _p(lag_funding=0, min_age=90)),
    ("A2-E19", "breadth",
     "Elargir a 30% par jambe (15 noms) diversifie le risque idiosyncratique de squeeze au prix d'un spread de funding plus faible.",
     "funding lisse 7j (lag 0) + min_age 90 + quintiles 30%",
     _p(lag_funding=0, min_age=90, quantile=0.3)),
    ("A2-E20", "ponderation",
     "Ponderation inverse-vol intra-jambe : reduit le poids des noms les plus volatils du quintile.",
     "funding lisse 7j (lag 0) + min_age 90 + invvol (vol30) + quintiles 20%",
     _p(lag_funding=0, min_age=90, invvol=True)),
    ("A2-E21", "turnover",
     "Bande de no-trade 10% (entree 20%, sortie 30%) : baisse le turnover et les frais (5.9%/an en v0).",
     "funding lisse 7j (lag 0) + min_age 90 + band 0.10 + quintiles 20%",
     _p(lag_funding=0, min_age=90, band=0.10)),
    ("A2-E22", "turnover",
     "Rebalance tous les 2 jours baisse le turnover sans perdre le signal.",
     "funding lisse 7j (lag 0) + min_age 90 + rebal 2 + quintiles 20%",
     _p(lag_funding=0, min_age=90, rebal=2)),
    ("A2-E23", "risque",
     "Vol targeting 20% annualise (vol 30j du net, levier max 2) : coupe le DD en regime agite.",
     "funding lisse 7j (lag 0) + min_age 90 + vol_target 0.20 + quintiles 20%",
     _p(lag_funding=0, min_age=90, vol_target=0.20)),
    ("A2-E24", "risque",
     "Vol targeting 15% annualise (plus prudent) : vise maxDD < 0.25.",
     "funding lisse 7j (lag 0) + min_age 90 + vol_target 0.15 + quintiles 20%",
     _p(lag_funding=0, min_age=90, vol_target=0.15)),
    ("A2-E25", "squeeze",
     "Filtre squeeze : exclure les noms dont |r7| > 50% (run-up ou crash extreme).",
     "funding lisse 7j (lag 0) + min_age 90 + squeeze_cap 0.5 (7j) + quintiles 20%",
     _p(lag_funding=0, min_age=90, squeeze_cap=0.5, squeeze_lookback=7)),
    ("A2-E26", "squeeze",
     "Filtre squeeze large : exclure les noms dont |r7| > 100%.",
     "funding lisse 7j (lag 0) + min_age 90 + squeeze_cap 1.0 (7j) + quintiles 20%",
     _p(lag_funding=0, min_age=90, squeeze_cap=1.0, squeeze_lookback=7)),
    ("A2-E27", "combinaison-primaire",
     "Variante principale v2 : signal frais lag 0 + listings >= 90j + bande de no-trade 10% + vol targeting 20%.",
     "funding lisse 7j (lag 0) + min_age 90 + band 0.10 + vol_target 0.20 + quintiles 20%",
     _p(lag_funding=0, min_age=90, band=0.10, vol_target=0.20)),
    ("A2-E28", "combinaison",
     "Variante diversifiee : quintiles 30% + invvol + cap 10% + vol targeting 20%.",
     "funding lisse 7j (lag 0) + min_age 90 + q0.3 + invvol + cap 0.10 + vol_target 0.20",
     _p(lag_funding=0, min_age=90, quantile=0.3, invvol=True, cap=0.10, vol_target=0.20)),
    ("A2-E29", "neutralite",
     "Residualiser le funding sur le momentum 30j en schema quantile (contre-test de E06 qui utilisait -z).",
     "funding lisse 7j (lag 0) + min_age 90 + residu momentum 30j + quintiles 20%",
     _p(lag_funding=0, min_age=90, residualize=True, mom_lookback=30)),
    ("A2-E30", "signal",
     "Mediane 7j du funding (au lieu de la moyenne) : robuste aux spikes de squeeze.",
     "funding median 7j (lag 0) + min_age 90 + quintiles 20%",
     _p(lag_funding=0, min_age=90, agg="median")),
    ("A2-E31", "nested",
     "Nested walk-forward : grille 24 configs (window 3/7/14 x q 0.2/0.3 x min_age 0/90 x vol_target none/0.20), choisie sur les 180 derniers jours du train, appliquee au test suivant ; aucun choix sur le test.",
     "grille nested 24 configs, lag 0, convention f_{t+1}",
     {"univers": "top50 volume quote median 30j, hist>=30j",
      "proto": "walk-forward purge train365/test90/embargo7 ; OOS=union test",
      "cout": "taker5bps+slippage1bp sur turnover ; funding realiste f_{t+1} facture",
      "holdout": "exclu (ts <= 2026-05-31)", "funding_convention": "next",
      "protocol": "nested", "lag_funding": 0, "train": 365, "test": 90,
      "embargo": 7, "selection_days": 180, "grid_full": True,
      "grid": default_grid(full=True)}),
    ("A2-E32", "nested",
     "Nested walk-forward restreint : min_age 90 impose par le diagnostic, grille 12 configs (window 3/7/14 x q 0.2/0.3 x vol_target none/0.20), selection sur 180 j du train.",
     "grille nested 12 configs (min_age 90 fixe), lag 0, convention f_{t+1}",
     {"univers": "top50 volume quote median 30j, hist>=30j",
      "proto": "walk-forward purge train365/test90/embargo7 ; OOS=union test",
      "cout": "taker5bps+slippage1bp sur turnover ; funding realiste f_{t+1} facture",
      "holdout": "exclu (ts <= 2026-05-31)", "funding_convention": "next",
      "protocol": "nested", "lag_funding": 0, "train": 365, "test": 90,
      "embargo": 7, "selection_days": 180, "grid_full": False,
      "grid": default_grid(full=False)}),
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
