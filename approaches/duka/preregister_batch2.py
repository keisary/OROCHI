"""DUKA — batch 2 : 4 essais supplémentaires pré-enregistrés APRÈS le round 1.

Motif (documenté dans PREREGISTRATION.md, addendum) : le round 1 (E01-E18) montre un
Sharpe brut ~0 pour le TSMOM sur l'univers filtré (36/48 FX) et un turnover/cost drag
élevé. Ces 4 essais testent les explications concurrentes AVANT leur évaluation :
- E19 : le trend vient-il des non-FX (indices, or, pétrole) ?
- E20 : les barres week-end bruitées détruisent-elles le signal (calendrier lun-ven) ?
- E21 : le momentum existe-t-il en transverse (XSMOM 12 mois) ?
- E22 : un rebalancement mensuel + horizons lents réduit-il assez les coûts ?
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from socle.registry.trials import count_trials, load_chain, preregister, verify_chain

TRIALS = Path("approaches/duka/trials.jsonl")

BASE = {
    "horizons": [5, 21, 63, 126, 252], "score": "sign", "target_vol": 0.10,
    "vol_span": 63, "vol_min_periods": 42, "vol_floor": 0.04, "vol_cap": 0.80,
    "cov_window": 63, "scale_mode": "cov", "w_cap": 0.08, "gross_cap": 3.0,
    "band": 0.5, "band_nref": 50, "rebalance_every": 1, "hold_days": 10,
    "slippage_bps": 0.5, "spread_factor": 0.5,
}

NON_FX = ["USA30.IDXUSD", "USA500.IDXUSD", "USATECH.IDXUSD", "FRA.IDXEUR", "DEU.IDXEUR",
          "GBR.IDXGBP", "CHE.IDXCHF", "JPN.IDXJPY", "HKG.IDXHKD", "XAUUSD",
          "LIGHT.CMDUSD", "BRENT.CMDUSD"]

PROTO2 = ("Batch 2 (pré-enregistré après round 1) ; DEV 2003-05-04..2018-12-31 uniquement ; "
          "mêmes données/nettoyage/coûts que round 1 (spread 0.5x + slippage 0.5 bp, stress x2) ; "
          "métriques Sharpe x sqrt(252), DSR avec n_trials cumulé projet + DUKA.")


def entries() -> list[dict]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []

    def add(i, role, hyp, params, famille):
        out.append({
            "id": i, "phase": "prereg2", "role": role, "famille": famille,
            "hypothese": hyp, "features": "rendements multi-horizons, vol EWMA, spread",
            "modele": "poids risque inverse vol + vol targeting 10% + bande/caps",
            "protocole": PROTO2, "params": params, "metrique": "sharpe_net_dev", "seuil": 0.8,
            "holdout": "EXCLU: panel tronque ts<=2018-12-31", "date_utc": now,
        })

    add("DUKA-E19", "variante_non_fx",
        "V8 : mêmes signaux/overlay que V1 mais restreint aux 12 instruments non-FX (9 indices, XAU, LIGHT, BRENT). "
        "Si le Sharpe brut devient positif, le drag vient des 36 paires FX redondantes ; sinon le trend n'existe nulle part dans le panel.",
        {**BASE, "symbols_filter": NON_FX}, "V8_non_fx")
    add("DUKA-E20", "variante_weekday",
        "V9 : calendrier lun-ven uniquement (retire samedi/dimanche, barres très fines ~130/j des lignes) ; "
        "les horizons 21/63/126/252 en lignes redeviennent 1/3/6/12 mois. Teste si le bruit week-end détruit le signal.",
        {**BASE, "calendar": "weekday"}, "V9_weekday")
    add("DUKA-E21", "variante_xsmom",
        "V10 : momentum transverse 12 mois (long tercile supérieur, short tercile inférieur, 0 sinon), "
        "inverse-vol + vol targeting 10%, rebalancement mensuel (21 dates), bande 0.5/50. Teste le momentum cross-section FX/indices.",
        {**BASE, "horizons": [252], "score": "xs_rank", "quantile": 1.0 / 3.0,
         "rebalance_every": 21}, "V10_xsmom")
    add("DUKA-E22", "variante_lente_mensuelle",
        "V11 : horizons lents {63,126,252}, rebalancement mensuel (21 dates), bande 1.0/50 : "
        "minimise le turnover et les coûts ; teste si le brut ~0 peut devenir positif net par réduction des frais.",
        {**BASE, "horizons": [63, 126, 252], "rebalance_every": 21, "band": 1.0},
        "V11_slow_monthly")
    return out


def main() -> int:
    have = {e["id"] for e in load_chain(TRIALS).get("entries", [])}
    todo = [e for e in entries() if e["id"] not in have]
    for e in todo:
        h = preregister(TRIALS, e)
        print(f"{e['id']} -> {h[:12]}")
    print("n_trials DUKA =", count_trials(TRIALS), "chain ok =", verify_chain(TRIALS),
          "last =", load_chain(TRIALS)["last_hash"][:12])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
