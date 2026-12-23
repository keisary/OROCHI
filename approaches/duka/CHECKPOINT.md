# DUKA — CHECKPOINT

## Étape 1 — LIT.md (2026-12-23)
- État : `approaches/duka/LIT.md` écrit (10 réf. : MOP 2012, Hurst-Ooi-Pedersen 2017,
  Baltas-Kosowski, Fung-Hsieh, Asness et al. 2013, carry FX Lustig/Menkhoff/Brunnermeier,
  vol targeting Moreira-Muir/Barroso-Santa-Clara/Harvey et al., coûts + DSR).
- Diagnostic : la v0 crypto A3 avait Sharpe brut ≈ 1,02 mais net 0,55 (turnover 0,54/j,
  coûts 6 bps, maxDD 0,45) → cohérent avec la littérature (trend = prime lente, diversifiée,
  faible turnover). Dukascopy = multi-actifs, coûts 5-20× plus faibles, DEV 2003-2018.
- Décision : continuer — étape 2 (données, univers filtré par coût, coûts pré-enregistrés).
- Prochaine étape : `PREREGISTRATION.md` + `src/data.py`, `src/costs.py` ; tests de validité
  des barres ; données persistées DEV uniquement (ts ≤ 2018-12-31).
