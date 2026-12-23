# A4 « Le Filtre » — Rapport (v2)

**Verdict : NO-GO** (décidé avant ouverture du hold-out 2026-06-01 → 2026-12-21)

## Hypothèse (H1)
Filtrer les signaux `tsmom_30` par la probabilité de succès apprise par méta-labeling triple-barrière (p > seuil, taille ∝ p − seuil) augmente le Sharpe net OOS par rapport à `tsmom_30` brut.

## Protocole
- Signal primaire : `tsmom_30` (signe du retour 30 j) → côté par (date, symbole) sur l'univers top-50.
- Label triple-barrière : horizon H = 14 j ; σ = vol réalisée 20 j × √14 ; k = 1.5 ; entrée close[t] ; chemin high/low t+1…t+14 ; label 1 si la barrière favorable (+kσ long / −kσ short) est touchée d'abord, 0 sinon. Deux barrières dans la même barre → 0 (conservateur). Taux de positifs : 18.9 %.
- Features (11, causales) : side, vol_20, ret_5, ret_30, funding z (funding 7 j z cross-sectionnel), taker ratio, dist_sma20, âge, z(quote_vol 30), dispersion, beta BTC.
- Modèle → LGBMClassifier(200 arbres, lr 0.05, 15 feuilles, min_child 100, subsample 0.8, colsample 0.8, reg_lambda 5, seed 42), ré-entraîné par fold.
- Walk-forward purgé : entraîner le méta sur les signaux des fenêtres train (365 j), évaluer test 90 j. Purge labels t+H<test_start.
- Poids → p > seuil ; poids brut = side × (p − seuil) ; renormalisation |w|=1 chaque jour ; 0 les jours sans sélection.
- Coûts → taker 5 bps + slippage 1 bp sur le turnover ; funding journalier ; stress couts ×2.
- Essais pré-enregistrés dans trials.jsonl (A4-E01 seuil 0.55 ; A4-E02 seuil 0.60 ; n_trials = 2 ; chaîne vérifiée).

## Chiffres OOS (dev ≤ 2026-05-31)
|| Essai | seuil | Sharpe | t | DSR | maxDD | Sharpe ×2 | turnover | total ret | signaux | jours investis |
||---|---|---|---|---|---|---|---|---|---|---|
|| A4-E01 | 0.55 | **0.996** | **2.38** | **0.974** | 0.725 | 0.781 | 0.598 | +1038 % | 5496 | 54.4 % |
|| A4-E02 | 0.60 | 0.943 | 2.25 | 0.962 | 0.639 | 0.739 | 0.498 | +698 % | 3841 | 44.1 % |

Référence sur la même fenêtre dev (même univers, mêmes coûts, mêmes splits) :
`tsmom_30` brut → Sharpe **0.741**, t **1.77**, DSR 0.893, maxDD 0.491, ×2 0.676, turnover 0.182.

### Portes de survie (COMMON.md) — meilleur essai A4-E01
|| Critère | Seuil | Valeur | Statut |
||---|---|---|---|
|| Sharpe net OOS | ≥ 0.80 | 0.996 | ✔ |
|| t-stat | ≥ 2.00 | 2.38 | ✔ |
|| DSR (n_trials=2) | ≥ 0.95 | 0.974 | ✔ |
|| maxDD | < 0.25 | 0.725 | ✘ |
|| Sharpe à coûts ×2 | ≥ 0.80 | 0.781 | ✘ |
|| Bat tsmom_30 (Sharpe) | > 0.80 | 0.996 (> 0.741 dev) | ✔ |
|| Bat tsmom_30 (t) | > 2.00 | 2.38 (> 1.77 dev) | ✔ |

## 3 raisons de ne pas croire
1. **Le maxDD explose (0.725 vs 0.491 pour tsmom_30)** : le filtre concentre le book (~4.8 noms/jour, 45 % des jours à plat) ; le Sharpe plus élevé s'accompagne d'une queue gauche bien plus épaisse, et la porte maxDD < 0.25 est très loin.
2. **L'edge est marginal face aux coûts** : turnover 0.598/jour (3× tsmom_30) ; à coûts ×2 le Sharpe tombe à 0.781 < 0.8. Toute hausse de frais, de slippage ou de capacité efface l'amélioration.
3. **Gain fragile et non confirmé hors échantillon** : 2 seuils essayés, AUC modeste (0.623), labels conservateurs (18.9 % de positifs, même-barre = échec), 54 % de jours investis seulement — le surcroît de Sharpe peut venir de quelques épisodes favorables ; le hold-out 2026-06-01 → 2026-12-21 n'a pas été vu et doit trancher.

## Littérature (LIT.md)
Voir `approaches/a4_filtre/LIT.md` pour les 10 références sur le méta-labeling, le triple-barrière, le sizing, la calibration et le vol targeting.

## Code
- `approaches/a4_filtre/src/features.py` : features v0 + v2 (features de regime / qualité).
- `approaches/a4_filtre/src/labels.py` : labels triple-barrière + labels « succès P&L ».
- `approaches/a4_filtre/src/portfolio.py` : construction du portefeuille avec plafonnement, vol targeting, cap de drawdown, rebalancement.
- `approaches/a4_filtre/src/meta.py` : méta-classifieur LightGBM + walk-forward prédiction.
- `approaches/a4_filtre/src/nested.py` : walk-forward imbriqué (sélection hyperparamètres + seuil dans le train).
- `approaches/a4_filtre/src/dataset.py` : construction du jeu de données (features v2 / labels tb / sign).
- `approaches/a4_filtre/inner_experiments.py` : expériences sur l'inner-validation uniquement.

## 3 raisons de croire le diagnostic
- Le book concentré (4.8 noms/jour, 32 % des jours = 1 seul nom) entraîne un maxDD de 0.725.
- Les probabilités du classifieur sont sur-confiantes (p=0.58 → vrai taux de 29 % décile 9).
- Le gain de Sharpe (0.996 vs 0.741) ne survit pas aux coûts ×2 (0.781 < 0.80).

Verdict : **NO-GO** — les portes maxDD et ×2 échouent ; le chantier est clos au profit d'autres approches (notamment le chantier composite en tant que briques réutilisables).
