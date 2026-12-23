# A2 — CHECKPOINT (deep/a2)

## État final — mission deep terminée (v2)

- **Verdict** : **GO** (5 variantes pré-enregistrées passent tous les seuils : A2-E35, E36, E37,
  E38, E39). Champion (max Sharpe) : **A2-E38** — `window 7, lag 0, quantile 0.3, min_age 90,
  invvol (vol30 plancher 0.5 %/j), rebal 1`, convention réaliste `f_{t+1}`.
  **Sharpe 1.892 | t 4.52 | DSR(40) 0.991 | maxDD 0.194 | Sh×2 1.523 | turnover 0.293 | total +505 %**.
  Convention moteur (`w_t·f_t`) : Sharpe 2.001, t 4.78, DSR 0.996, DD 0.192.
- **Famille passante** : Sharpe 1.704–1.892, DD 0.174–0.201, ×2 1.43–1.67, turnover 0.198–0.293 ;
  E35 (band) 1.888 / DD 0.186 / ×2 1.668 / turnover 0.198 ; E37 (squeeze) 1.884 ; E39 (q40 %) 1.752.
- **n_trials = 40** (14 v0 + 26 deep), budget atteint, chaîne SHA-256 valide. Aucun essai ajouté
  depuis (la robustesse de `analyze.py` est diagnostique, hors registre).
- **Diagnostic** : convention `f_{t+1}` retire 0.13 de Sharpe à E08 (1.068 → 0.933) ; squeezes de
  nouveaux listings = queue principale (noms ≤ 90 j : 9.1 % des obs, −11.3 % du P&L) ; filtre âge
  90 + lag 0 + quintiles 30 % amènent E19 à 1.678 / DSR 0.971 / DD 0.251 (échec DD de 8 bps) ;
  E35–E39 (band, invvol, squeeze, breadth, band+VT) passent tous.
- **Nested** (E31/E32) : 1.014 / 1.355 de Sharpe, DD 0.53 — la sélection sur 180 j est bruitée
  (16 configs différentes sur 24 folds) ; résultat négatif documenté.
- **Robustesse E38** : bootstrap blocs 21 j (3 seeds) p05 1.16–1.20, p95 2.57–2.62, P(SR<0.8) ≤ 0.008 ;
  retrait 10 meilleurs jours → 1.55 ; winsor funding ±1 % → 1.80 ; leave-one-symbol-out → 1.67–1.80 ;
  PBO 0.405 ; concentration max |w| 0.209 (à surveiller ; E39 max 0.05, E35 max 0.071).
- **Fichiers** : `LIT.md`, `REPORT.md` (146 l.), `README.md`, `CHECKPOINT.md`, `trials.jsonl` (40),
  `src/{signals,pipeline,nested,data,evaluate}.py`, `tests/` (32 verts), `preregister{,_v2,_v3}.py`,
  `run.py`, `analyze.py`, `reports/A2.json` (v2), `reports/A2.md`, `reports/A2.robustness.json`.
- **Prochaine étape** : revue indépendante (REVIEW.md v2) puis, si confirmé, ouverture unique du
  hold-out par l'orchestrateur.

## Journal
- 2026-12-23 02:35 — LIT.md + diagnostic v0 (E08 réaliste 0.933 / DD 0.537). Commits `fd90fbe`, `f7c3524`.
- 2026-12-23 02:55 — src v2 (min_age, lag0, squeeze, invvol, band, vol target, nested) + 11 tests.
- 2026-12-23 03:00 — pré-enregistrement E15–E32 (total 32) ; run batch 2 → E19 1.678 / DSR 0.977 /
  DD 0.2508 (échec DD de 0.8 bp), E20/E25/E29 ~1.56–1.60.
- 2026-12-23 03:30 — fix routage band (`float(band)`), test band-wired (32 tests) ; pré-enregistrement
  E33–E40 (total 40) ; run batch 3 → 5 PASS, champion E38 (1.892 / 4.52 / 0.991 / 0.194), verdict GO.
- 2026-12-23 03:55 — analyze.py / A2.robustness.json, REPORT.md v2, README, copie reports/A2.md.
