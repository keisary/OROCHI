# OROCHI — rapport quotidien (2026-12-22/23) — clôture Phase 2 + Phase 3

## État final : 9/9 approches livrées, 0 GO

- **Phase 1 (socle)** : terminée — 46 tests ; données `crypto_1d` (517 perps), `funding_1d`,
  `duka_1d` (93 instruments) ; `data/intraday_a8/` (30 perps, 5 m, 9,45 M barres).
- **Phase 2 (9 approches)** : 9 builders + reviewers (2 reviews par l'orchestrateur après
  coupure crédits) ; 9 branches mergées sur `main` ; chacune REPORT.md + REVIEW.md +
  trials.jsonl + tests verts. **47 essais** pré-enregistrés (chaîne agrégée valide).
- **Phase 3** : verdict global = **0/9 survivant → pas de GO → hold-out 2026-06-01 →
  2026-12-21 JAMAIS ouvert** (règle pré-enregistrée). `reports/FINAL.md` écrit.

## Classement (Sharpe OOS net, dev ≤ 2026-05-31)

| rang | approche | Sharpe | t | DSR | maxDD | ×2 | n_trials | verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | A2 Le Porteur | 1.068 | 2.55 | 0.788 | 0.521 | 0.860 | 14 | NO-GO |
| 2 | A4 Le Filtre | 0.996 | 2.38 | 0.974 | 0.725 | 0.781 | 2 | NO-GO |
| 3 | A1 Le Classeur | 0.992 | 2.37 | 0.912 | 0.519 | 0.468 | 4 | NO-GO |
| 4 | A6 Le Joueur | 0.798 | 1.91 | 0.918 | 0.612 | 0.262 | 2 | NO-GO |
| 5 | A3 Le Trend | 0.548 | 1.31 | 0.788 | 0.453 | 0.073 | 2 | NO-GO |
| 6 | A9 Le Lecteur | 0.443 | 1.06 | 0.503 | 0.830 | 0.432 | 4 | NO-GO |
| 7 | A8 L'Œil | 0.166 | 0.23 | 0.099 | 0.183 | −0.108 | 9 | NO-GO |
| 8 | A5 Le Monde | 0.068 | 0.16 | 0.131 | 0.818 | −0.533 | 6 | NO-GO |
| 9 | A7 Le Réseau | −0.600 | −1.43 | 0.002 | 0.924 | −0.852 | 4 | NO-GO |

Référence : `tsmom_30` 0.741 / t 1.77 ; `random_5_5` −0.239.

## Enseignement clé
4 approches battent `tsmom_30` en Sharpe mais toutes meurent sur **maxDD** (0.45–0.73 vs
seuil 0.25) et **coûts ×2**. Pister pour v2 : contrôle du risque + turnover + combinaison
A2×A4×A1.

## Incident
Provider épuisé (`403 Insufficient balance`) à 03:01 UTC → subagents KO ; A6 (builder
interrompu) terminé par l'orchestrateur (tests, run.py, run 80 min CUDA) ; reviews A5/A6
par l'orchestrateur.
