# DUKA1H — CHECKPOINT

## Étape 1-2 : LIT + PREREGISTRATION + trials pré-enregistrés (2026-12-23)

**État** : `LIT.md` (8 références, diagnostic DEV brut), `PREREGISTRATION.md`
(nettoyage, spread proxy DEV, juge, 23 essais) et `trials.jsonl` (23 essais, chaîne
SHA-256 valide, n_trials chantier = 23 ; cumul projet 139 + 23 = **162**).

**Chiffres clés (audit DEV, brut, sans coûts)** — 79 instruments présents en
2015-2020, 78 avec spread proxy (XAGAUD exclu), 42 549 heures, 2,37 M barres :
- Overnight indices (fenêtre de séance locale, DEV) : USA500 +6,1 %/an (Sharpe 0,48)
  vs intraday +5,7 % (0,44) ; USATECH +12,0 (0,88) vs +9,0 (0,56) ; DEU +11,9 (0,90)
  vs −4,3 (−0,28) ; ESP +11,7 (0,88) vs −13,4 (−0,85) ; USSC2000 (2019-20) +16,9
  (0,81) vs −5,8 (−0,28).
- Coût 2 jambes/jour (spread proxy DEV) : USA500 3,3 bps → 8,3 %/an ; DEU 5,8 bps
  → 14,5 %/an ; USATECH 3,7 → 9,3 %/an.
- Gao 1h (première heure ET → dernière heure ET) : corr USA500 −0,09, USATECH
  −0,06, DEU 0,00 → pas de momentum intraday à cette résolution.
- TSMOM horaire FX : corr(passé k h, 1 h suivante) ≈ |0,01| pour k=1-240 h.
- Overnight : autocorr −0,10 à −0,17 ; corr(intraday t, overnight t+1) = −0,15
  (USA500) ; conditionnel intraday<0 : 3,9 bps/nuit tradée vs coût 3,3 bps.
- Gap week-end : majeurs FX −2 à −6 bps (t −2 à −3,7) mais coût 2-4 bps.

**Décision** : passer à l'implémentation (`src/`, `tests/`, `run.py`) et évaluer les
23 essais sur DEV seule. Aucun chiffre net n'a encore été calculé.

**Prochaine étape** : code + ≥ 8 tests (no-lookahead), run DEV, ablations,
REPORT.md + reports/DUKA1H.json + reports/DUKA1H.md.
