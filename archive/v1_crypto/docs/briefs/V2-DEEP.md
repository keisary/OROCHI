# OROCHI v2 — brief de recherche profonde (règles communes aux deep-dives)

Lis `D:/OROCHI/docs/OBJECTIVE.md` (objectif + critères d'acceptation + règles de décision),
puis `docs/briefs/COMMON.md` (protocole du juge, inchangé), puis le REPORT.md de ton approche.

## Ta mission
Faire passer TON approche du screening v0 (2–4 essais, modèle par défaut) à une vraie
étude : diagnostic → littérature → données → implémentation profonde → verdict argumenté.
Tu peux tout changer de l'approche (features, modèle, cible, portefeuille, risque) sauf le
juge (univers top-50, coûts, walk-forward purgé, DEV ≤ 2026-05-31, seuils d'OBJECTIVE.md).

## Les 4 étapes obligatoires

### 1. LITTÉRATURE → `approaches/<aN>/LIT.md` (1–2 pages)
- 4–8 références (papiers, livres, blogs quant sérieux) sur l'effet exploité.
- Ce que dit la littérature sur : où l'effet existe, quand il échoue, les hyperparamètres
  typiques, les performances publiées, les coûts.
- **Diagnostic** : notre échec v0 est-il cohérent avec la littérature ? Qu'est-ce qui manque
  (signal, calibration, sizing, risque, coûts, univers, horizon) ?
- Premier commit : `AN: LIT.md — <conclusion clé>`.

### 2. DONNÉES → compléter les features / labels / échantillons
- Ce que nos données (crypto_1d + funding_1d, 517 perps, 2019-09→2026-05) permettent.
- Construire les features manquantes identifiées par la littérature, toutes causales.

### 3. IMPLÉMENTATION PROFONDE (le cœur)
- **Sélection d'hyperparamètres DANS le train** (nested walk-forward : la validation reste
  dans la fenêtre train ; jamais de choix sur le test OOS). Documente la grille et le critère.
- **≥ 3 seeds** ou ≥ 3 variantes pré-enregistrées, dispersion rapportée (min/max).
- **Ablations** : retirer chaque composant (feature, filtre, seuil, couche) → mesurer.
- **Risk overlay** dès que le signal brut a un Sharpe : vol targeting (cible annuelle, ex.
  30–50 %), cap de drawdown, plafond de concentration (max |w_i|), éventuellement scaling
  exponentiel des scores. C'est le levier n°1 (maxDD) — traite-le comme partie du design.
- **Coûts** : le turnover est le tueur n°2 → rebalance moins fréquente, seuils de no-trade.
- Chaque essai pré-enregistré (`socle.registry.trials.preregister`) AVANT l'évaluation.

### 4. CHECKPOINT (obligatoire après chaque étape, même en cours)
`approaches/<aN>/CHECKPOINT.md` : état, ce qui marche, chiffres clés, décision, prochaine
étape. Commit immédiat : le travail doit être reprenable depuis ce fichier seul.

## Règles pratiques
- Worktree et branche : voir ton prompt de dispatch (pas de push, pas de merge sur main).
- Interpréteur : PY (3.14.9, sklearn/lightgbm) ou PY313 (torch CUDA) selon l'approche.
- 429 → attendre 5 min et relancer. 403 billing → CHECKPOINT.md + rendre la main.
- Fin de mission : mettre à jour `REPORT.md` (v2), `reports/<AN>.json`, et rendre un résumé
  court (verdict, chiffres, ce qui a été appris).

## Définition de fin
- Soit un candidat passe TOUS les critères d'OBJECTIVE.md → dis-le clairement (vérifie
  chaque seuil, cite n_trials total) ;
- soit le budget est épuisé (≤ 40 essais ou 2 jours) → « non concluant », avec
  LIT.md + chiffres + raisons.
