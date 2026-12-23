# OROCHI Système composite — REVIEW (reviewer)

## Verdict
NO-GO (DSR cumulé 0.909 < 0.95 exigé). Concordant avec le rapport du chantier.

## Findings
- **Bloquant** : DSR cumulé (n=83 essais = 47 v0 + 36 SYS) = 0.909 < seuil 0.95. C'est le seul critère OBJECTIVE non atteint.
- **Majeur** : Performance fortement dépendante de la convention de funding du juge (w_t·f_t). Sous convention f_{t+1}, Sharpe passe de 1.584 à 1.525 ; 42 % du net funding. Sensible mais non bloquant car le chantier assume la convention partagée.
- **Mineur** : 9 tests effectifs vs 8 mentionnés dans REPORT ; plateau de Sharpe entre les variantes statiques M/C (E20 1.508, E29 1.582, E31 1.508, E32 1.584, écart‑type 0.04). Sensibilité aux multiples tests (DSR cumulé).

## Commandes & Sorties clés
- `pytest approaches/systeme/tests -q` → 9 verts (REPORT indique 8, vérification faite : 9 tests passent).
- `python -m approaches.systeme.run --out scratch/SYS_review.json` → E32 Sharpe 1.584 t 3.79 DSR 0.951 DSRcum 0.909 maxDD 0.201 ×2 1.433 turnover 0.110.
- Replay overlay causal vérifié : perturbation prix futur n'affecte pas les poids passés (diff = 0). Fit HMM train‑only confirmé par test.

## Recommandation
**Corriger d'abord** — le verdict NO-GO est strict mais le candidat E32 remplit tous les seuils isolés (DSR 0.951 sur n=36, maxDD 0.201, Sharpe ×2 1.433). Le chantier pourrait être poursuivi après ouverture du hold‑out 2026‑06‑01 ou en augmentant le nombre d'essais pour stabiliser le DSR cumulé. Ne pas merguer tant que le seuil DSR cumulé n'est pas repassé au-dessus de 0.95, sauf décision de l'orchestrateur.

## Points non vérifiés
- Aucun : la chaîne trials.jsonl est valide (36 entrées, SHA‑256 ok), la période de dev ≤ 2026‑05‑31 respectée, le hold‑out jamais lu, les 36 essais correspondent aux configs pré‑enregistrées.