# OROCHI — ouverture unique du hold-out pour A2-E38 (protocole pré-enregistré)

Date de rédaction : 2026-12-23, AVANT exécution (commit de ce fichier avant le run).

## Candidat
- **A2-E38** — paramètres figés dans `approaches/a2_porteur/trials.jsonl` (entrée A2-E38) :
  funding lissé 7 j, lag 0, quintiles 30 %, âge min 90 j, pondération inv-vol, rebalance
  quotidienne ; convention `w_t · f_{t+1}` ; coûts taker 5 bps + slippage 1 bp.
- Aucun nouveau réglage, aucune re-sélection : la recette est rejouée telle quelle.
- Réf. dev (≤ 2026-05-31, OOS 2086 j) : Sharpe 1.892, t 4.52, DSR(40) 0.991, DSR(n=114) 0.976,
  maxDD 0.194, ×2 1.523, turnover 0.293 ; review indépendant : GO concordant, 0 bloquant,
  1 majeur (biais séquentiel du batch 3), 5 mineurs.

## Données et période
- Panel complet `crypto_1d` + `funding_1d` jusqu'au **2026-12-21** inclus (la barre 2026-12-22
  est partielle → exclue).
- Hold-out évalué : **2026-06-01 → 2026-12-20** (dernière date dont le rendement t→t+1 est
  connu dans la période ; le 2026-12-21 n'a pas de lendemain complet dans le panel).
- Mêmes univers (top-50 volume, âge ≥ 30 j), mêmes fonctions (`build_weights`,
  `evaluate_variant`), même convention de funding.

## Critères de lecture (fixés avant le résultat)
- **CONFIRMÉ** : Sharpe net hold-out > 0 ET rendement total > 0.
- **CONFIRMATION FORTE** : Sharpe net hold-out ≥ 0.8 (seuil d'acceptation dev).
- **ÉCHEC** : Sharpe net ≤ 0 ou rendement total ≤ 0.
- Comparaison : `tsmom_30` sur la même période, mêmes coûts.
- Attente honnête (review) : ~1.0–1.9 de Sharpe, pas 1.89 acquis (biais séquentiel).

## Consignation
- Résultat écrit tel quel dans `reports/A2-HOLDOUT.json` (aucun retraitement).
- Entrée `A2-HOLDOUT` ajoutée à `approaches/a2_porteur/trials.jsonl` (pré-enregistrée dans
  le même script, avant l'évaluation) → n_trials passe à 41.
- Résumé dans `reports/FINAL.md` et `docs/V2-STATUS.md`.
