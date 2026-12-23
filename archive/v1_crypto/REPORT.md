# A1 « Le Classeur » — Rapport d'évaluation v2

**Verdict : NO-GO** — Meilleur essai pré-enregistré : **A1-E05** (LGBM h=7, rangs, R=1) — 
Sharpe net OOS **0.622**, t **1.49**, DSR **0.486**, maxDD **0.319**, Sharpe ×2 **0.243**, turnover **0.433**.
L'essai primaire **A1-E01** (LGBM h=1) échoue : Sharpe 0.744, t 1.78, DSR 0.764, maxDD 0.749, ×2 0.274.

## 1. Objectif et contexte

Réplique du système de trading crypto-perps (Binance USDT-M, univers liquide top-50) qui gagne de l'argent après coûts, hors échantillon, de façon statistiquement défendable.

## 2. Résultats OOS (net, 2086 jours, 2020-09-14 → 2026-05-31)

|| essai | modèle | h | poids | Sharpe | t | DSR | maxDD | turnover | Sharpe ×2 |
|---|---|---|---|---|---|---|---|---|---|---|
| ** Meilleur ** | A1-E05 | LGBM | 7 | rangs | **0.622** | **1.49** | **0.486** | **0.319** | **0.433** | **0.243** |
| A1-E02 | LGBM | 7 | décile | 0.122 | 0.29 | 0.224 | 0.847 | −0.171 |
| A1-E06 | LGBM | 7 | rangs | R=5 | 0.371 | 0.89 | 0.265 | 0.296 | 0.229 | 0.153 |
| A1-E07 | LGBM | 7 | rangs | R=5 + vol 25% | 0.393 | 0.94 | 0.283 | 0.287 | 0.240 | 0.152 |
| A1-E08 | LGBM | 7 | rangs | R=5 + vol 25% + beta | 0.317 | 0.76 | 0.225 | 0.318 | 0.151 | 0.152 |
| A1-E05 | LGBM | 7 | rangs | R=1 | **0.622** | **1.49** | **0.486** | **0.319** | **0.433** | **0.243** |

## 3. Diagnostic détaillé (E05, le champion)

### 3.1 Coût structurel (bps/jour)
- **Gross Sharpe** 1.42 → mean 9.75 bps/day, sd 131 bps/day
- **Frais** : 2.60 bps/day (turnover 0.433 × 6 bps)
- **Funding** : 2.88 bps/day (longs +1.33, shorts +1.55) — les noms à funding fortement négatif coûtent 3.4 bps/day en shorts
- **Net** : 4.27 bps/day → Sharpe 0.62

### 3.2 Year-by-year Sharpe (net)
- 2020 : −0.98 | 2021 : −0.27 | 2022 : +0.76 | 2023 : −1.70 | 2024 : +2.60 | 2025 : +1.96 | 2026 : −0.82

### 3.3 Caractéristiques du portefeuille
- **noms tenus** : moyenne 49.7 / jour (sur 50 noms éligibles)
- **weight max** moyen : 0.0398 (plafond cap 0.05)
- **turnover** : 0.433 / jour (adjust 40%, enter+exit 6%)
- **IC OOS** : 0.1217 (IR 0.577) — significatif mais pas suffisant
- **Rank autocorrélation** (score jour/j) : 0.865

### 3.4 Sous-periodes (critère 3)
- **s1** (2020-09→2022-06) : net Sharpe −0.19 / gross 0.38
- **s2** (2022-07→2024-06) : net Sharpe +1.04 / gross 1.94
- **s3** (2024-07→2026-05) : net Sharpe +1.93 / gross 2.62

## 4. Enseignements tirés

- **IC** (0.122) et **année** : le signal est réel mais **année-dépendant** ; 2021 et 2026 furent perdants
- **Rebalancing premium** : R=1 capte une alpha quotidienne (~3.8 bps/day) que R=5 supprime (−40% de gross)
- **Funding** est le plus grand poste de coût (2.88 bps/day) — vient du shorting de noms à funding fortement négatif (−20 bps/day avg)
- **Rank weights** (vs déciles) réduisent le turnover (0.43 vs 1.07) mais concentrent le risque sur moins de noms
- **Vol target** 25% apporte une légère amélioration (DD 0.319 → 0.287) mais le gross Sharpe chute (−40% de R=1 → 0.393)
- **Moteur LGBM** avec features v2 (74 = 35 brutes + 35 rangs + 4 régime) ; IC 0.122 contre 0.072 pour v0 ; pourtant net Sharpe 0.62 vs 0.992 pour E03 v0 (MLP) — LGBM moins robuste que MLP sur ce univers

## 5. Hypothèses v2 (trial design)

- **H2a** : features v2 (rangs + caractéristiques de risque) augmentent le RankIC
- **H2b** : poids lineaires en rang (44 noms, plafond 0.05) dominent les déciles de 4 noms en Sharpe net et turnover
- **H2c** (partiellement validé) : R=1 est optimal ; R=5 détruit l'alpha de rebalancement quotidien
- **H2d** : le funding est le coût dominant ; le filtrage des noms à funding négatif pourrait récupérer ∼3.4 bps/day
- **H2e** : le modèle MLP (petit, 64-32) était le meilleur de v0 (0.992) ; avec v2 features, LGBM dépasse mais net Sharpe reste bas

## 6. Critères COMMON (checks)

- Sharpe ≥ 0.8 : **NON** (0.622)
- t ≥ 2 : **NON** (1.49)
- DSR ≥ 0.95 : **NON** (0.486 avec n_trials=9 ; seuil requis ∼1.5)
- maxDD < 0.25 : **NON** (0.319)
- Sharpe ×2 ≥ 0.8 : **NON** (0.243)
- Battement tsmom_30 : **NON**
- Battement random_5_5 : **OUI**

## 7. Conclusion

Le verdict **NO-GO** est justifié. Malgré un IC OOS significatif (0.122) et un gross Sharpe correct (1.42), les coûts structurels (funding + fees) consomment plus de la moitié du brut (56%). Le net Sharpe de 0.62 est bien en dessous du seuil 0.8 requis, et le DSR de 0.486 est bien en dessous du seuil 0.95 (qui nécessite ∼1.5 avec n_trials=9). 

Le principal levier manquant est le **funding** : 2.88 bps/day (35% du brut). Un filtre d'exclusion des noms à funding négatif dans la jambe short pourrait récupérer ∼3.4 bps/day, mais testerait la perte alpha associée. Le **rééquilibrage quotidien** (R=1) est essentiel pour capter la prime de réversion à court terme ; tout allongement (R≥5) supprime cette alpha. Enfin, le **modèle LGBM** avec features enrichies améliore l'IC mais reste moins robuste que le MLP de v0 sur cet univers.

Le chantier **A1** est clos en **NO-GO** : aucuns essais pré-enregistrés ne satisfont tous les seuils COMMON. Le mieux classé (A1-E05) obtient Sharpe 0.622, DSR 0.486, maxDD 0.319. Pour progresser, les prochains leviers sont : (1) filtre funding sur la jambe short, (2) modèle MLP avec features v2 et label net, (3) horizon h=1 (signal court terme), (4) possible combinaison d'ensemble LGBM+MLP.

**TOTAL n_trials** pré-enregistrés : **9** (4 v0 + 5 v2).  
Budget : non atteint (seuil 40 essais ou 2 jours).  
Prochaine étape : les enseignements ci-dessus peuvent servir de base à une nouvelle approche (ex. A2, approche composite).