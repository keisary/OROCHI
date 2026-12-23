# OROCHI — objectif et critères d'acceptation (v2, 2026-12-23)

## L'objectif (le seul, à garder au centre de chaque décision)

Construire un système de trading crypto-perps (Binance USDT-M, univers liquide top-50)
qui **gagne de l'argent après coûts, hors échantillon, de façon statistiquement
défendable** — donc déployable en réel. Tout le reste (élégance, littérature,
architecture) n'est là que pour servir cet objectif. S'il ne rapporte rien, il ne compte pas.

## Ce que la v0 (screening) a établi — et ce qu'elle n'a PAS établi

- 9 approches, 47 essais pré-enregistrés, 0 GO ; 4 battent `tsmom_30` (0.741) en Sharpe net :
  A2 1.068, A4 0.996, A1 0.992, A6 0.798. Les tueurs : **maxDD (0.45–0.73)** et **coûts ×2**.
- Ce n'est PAS un verdict sur les familles : 2–4 essais par approche, ~35 min par builder,
  aucun réglage d'hyperparamètres, 1 seed, pas d'ablation, pas de couche de risque.
- Les briques non rentables peuvent resservir (détecteur de régime, filtres, features) :
  une approche qui échoue à gagner peut être bonne à détecter les changements de régime
  → réutilisable dans un système composite (H-MoE, gating de régime, ensemble conditionnel).

## Critères d'acceptation (définition de « satisfaisant »)

Un candidat — approche seule **ou** système composite — est RETENU s'il vérifie, sur la
période de dev (≤ 2026-05-31, OOS walk-forward purgé 365/90/7, net de coûts 5+1 bps + funding) :

1. **Seuils** : Sharpe net ≥ 0.8 ; t ≥ 2 ; DSR ≥ 0.95 (sur le `n_trials` TOTAL cumulé) ;
   maxDD < 0.25 ; Sharpe à coûts ×2 ≥ 0.8 ; bat `tsmom_30` (0.741) et `random_5_5` (−0.239).
2. **Réplication** : ≥ 3 seeds (ou ≥ 3 variantes pré-enregistrées) avec dispersion rapportée.
3. **Robustesse de période** : positif dans au moins 2 des 3 sous-périodes
   (2020-09→2022-06, 2022-06→2024-06, 2024-06→2026-05).
4. **Turnover** ≤ 1.0 / jour (sinon le ×2 coûts le tuera).
5. **Reproductible** (`run.py`, seeds fixées) et revu (`REVIEW.md` sans bloquant).

Si un candidat passe : le hold-out 2026-06-01 → 2026-12-21 est ouvert **une seule fois**,
pour lui seul → OROCHI v1 (étape suivante : paper trading réel).

## Règles de décision (continuer / arrêter / pivoter)

- Chaque chantier a un budget : ≤ 40 essais pré-enregistrés OU 2 jours (premier des deux).
  Au-delà sans remplir les critères → chantier « non concluant », documenté (LIT.md,
  essais, chiffres), et on passe au suivant.
- Une approche qui échoue n'est pas jetée : documenter ce pour quoi elle est bonne
  (régime, filtre, feature) → brique du système composite.
- Ont droit à un chantier profond : **A2, A4, A1, A6** (les 4 qui battent la baseline).
  Les autres (A3, A5, A7, A8, A9) alimentent le chantier **composite** (briques, features,
  sorties réutilisables).
- Le chantier **système composite** (H-MoE / gating de régime / combinaisons) est un chantier
  de plein droit : briques = signaux des approches + détecteur de régime (vol, tendance,
  HMM sur rendements), allocation conditionnelle, méta-modèle qui choisit l'expert par régime.

## Règles de travail (deep-lab)

1. **Littérature d'abord** (`approaches/<aN>/LIT.md`) : ce que dit la littérature sur l'effet,
   les cas où ça marche/échoue, les hyperparamètres typiques — PUIS diagnostic de l'échec v0
   au regard de la littérature.
2. **Données** ensuite : ce que nos données permettent, ce qui manque, features à construire.
3. **Implémentation profonde** : nested walk-forward pour les hyperparamètres (jamais de choix
   sur le test), ≥ 3 seeds, ablations composant par composant, risk overlay (vol targeting,
   cap de drawdown, plafond de concentration).
4. **Checkpoint après chaque étape** : `approaches/<aN>/CHECKPOINT.md` (état, chiffres,
   décision, prochaine étape) + commit immédiat → reprise possible après coupure.
5. **Essai pré-enregistré** dans `trials.jsonl` avant chaque évaluation ; chaîne vérifiée.
6. **429 sur un sub-agent → attendre 5 min → relancer.** 403 billing → checkpoint + main.
7. Hold-out jamais lu avant la phase finale. Interdits : push, merge sur main
   (orchestrateur seul), modifier `socle/` sans demande écrite.
