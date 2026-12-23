"""DUKA — batch 3 : 1 essai pré-enregistré (non-FX, horizons lents, mensuel).

E19 (non-FX, multi-horizons avec 5/21 j) était pollué par les horizons courts, négatifs
sur ce panel ; E22 (lents, mensuel, tout l'univers) donne le meilleur net (+0,085) mais
reste noyé par les 36 FX. E23 combine les deux : non-FX + lents + mensuel, pour mesurer
la meilleure configuration plausible avant de conclure.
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

ENTRY = {
    "id": "DUKA-E23", "phase": "prereg3", "role": "variante_best_case",
    "famille": "V12_nonfx_slow_monthly",
    "hypothese": "Meilleure configuration plausible : non-FX (9 indices, XAU, 2 energies) + horizons lents "
                 "{63,126,252} + rebalancement mensuel + bande 1.0/50. Teste si le trend lent non-FX "
                 "atteint au moins le seuil de Sharpe net 0.8 ; attendu 0.2-0.4 au mieux.",
    "features": "rendements 63/126/252 j, vol EWMA 63 j, spread",
    "modele": "poids risque inverse vol + vol targeting 10% + covariance 63 j + cap 8% + bande 1.0/50",
    "protocole": ("Batch 3 (pre-enregistre avant evaluation) ; DEV <= 2018-12-31 ; univers 48 instruments "
                  "filtre cout ; couts spread 0.5x + slippage 0.5 bp, stress x2 ; Sharpe x sqrt(252) ; "
                  "DSR n_trials cumule."),
    "params": {**BASE, "horizons": [63, 126, 252], "symbols_filter": NON_FX,
               "rebalance_every": 21, "band": 1.0},
    "metrique": "sharpe_net_dev", "seuil": 0.8,
    "holdout": "EXCLU: panel tronque ts<=2018-12-31",
    "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}


def main() -> int:
    have = {e["id"] for e in load_chain(TRIALS).get("entries", [])}
    if ENTRY["id"] not in have:
        h = preregister(TRIALS, ENTRY)
        print(ENTRY["id"], "->", h[:12])
    print("n_trials DUKA =", count_trials(TRIALS), "chain ok =", verify_chain(TRIALS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
