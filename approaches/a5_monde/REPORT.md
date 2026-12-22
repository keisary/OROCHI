# A5 — Le Monde : rapport final (verdict NO-GO)

## Hypothèse
Un générateur conditionnel de rendements cross-section par régime (DDPM léger ou WGAN-GP)
peut (a) augmenter l'entraînement d'un modèle supervisé et (b) révéler des régimes adverses
où `tsmom_30` et `carry_7` perdent. Définition de GO (brief A5) : le Sharpe OOS net du modèle
augmenté dépasse celui du modèle réel pur ET tous les seuils COMMON (Sharpe ≥ 0.80, t ≥ 2,
DSR ≥ 0.95, maxDD < 0.25, Sharpe ×2 ≥ 0.80, bat `tsmom_30` et `random_5_5`).

## Protocole (pré-enregistré, `trials.jsonl`, `n_trials = 6`, chaîne vérifiée)
- Données : `PanelStore("D:/OROCHI/data")`, `crypto_1d` + `funding_1d` tronqués à
  `ts <= 2026-05-31` (2019-09-08 → 2026-05-31, 500 symboles, 2458 dates ; OOS 2086 jours).
  Hold-out 2026-06-01 → 2026-12-21 non touché.
- Univers / coûts / walk-forward : règle COMMON (top-50 par volume quote médian 30 j,
  taker 5 bps + slippage 1 bp sur turnover, funding journalier, train 365 / test 90 /
  embargo 7, `socle.backtest.*`).
- Monde synthétique : matrice dense 30 actifs (top volume, complets depuis 2020-11-02),
  fenêtres 20 j × 30 ; régime causal = 2×vol_hi + (1 − trend_up) : 0 vol_lo/up,
  1 vol_lo/down, 2 vol_hi/up, 3 vol_hi/down (vol20 vs médiane 365 j, tendance = somme 20 j).
- E01 : générateurs entraînés sur 2023 (346 fenêtres), test réels 2024-01-01→2024-06-30
  (30 actifs, features prix 7, label z-score J+1, HistGB). Critères : kurt_ratio ≥ 0.5,
  |ΔACF1| ≤ max(0.10, 0.5|ACF1_réel|), |Δcorr| ≤ 0.10, std_ratio ∈ [0.5, 2],
  TSTR IC > 0 et ≥ 0.25 × TRTR IC. Sélection : DDPM si passe, sinon WGAN-GP, sinon bootstrap.
- E02/E03 : HistGB (max_iter=200, lr=0.05, depth 4, feuille 50, l2=1.0) sur 7 features
  prix ; poids = z-score cross-sectionnel des prédictions borné ±2σ, dollar-neutre, |w|=1.
  E03 ajoute 1:1 de lignes synthétiques (générateur retenu, ré-entraîné par fold sur la
  fenêtre train 365 j, folds < 150 fenêtres denses non augmentés : 19/24 augmentés).
- E05/E06 : même paire avec score lissé 5 j causal (robustesse turnover).
- E04 : monde bootstrap conditionnel complet, 40 scénarios × 4 régimes (120 j = 30 burn-in
  + 90 éval), baselines du socle `tsmom_30` et `carry_7`, coûts 6 bps + funding.

## E01 — validation du monde synthétique (train 2023 → test 2024 S1, 30 actifs)
| générateur | std | kurt | ACF1(\|r\|) | corr croisée | TSTR IC (t) | TRTR IC | critères |
|---|---|---|---|---|---|---|---|
| réel (référence) | 0.0348 | 3.784 | 0.000 | 0.626 | — | 0.0236 (1.49) | — |
| DDPM PCA+vol | 0.0384 | 2.727 | −0.0365 | 0.559 | −0.0168 (−1.13) | 0.0236 | faits OK, TSTR KO |
| WGAN-GP | 0.0033 | 2.835 | −0.0655 | 0.803 | −0.0271 (−1.35) | 0.0236 | std/corr/TSTR KO |
| bootstrap blocs | 0.0494 | 3.604 | −0.0073 | 0.650 | +0.0083 (0.59) | 0.0236 | passe → retenu |

Lecture : le WGAN-GP s'effondre (std 9.6 % de la réelle, corr 0.80) malgré 150 pas et
2 pas de critique ; le DDPM reproduit correctement les faits stylisés (kurt 0.72×, ACF1 à
0.037, corr à 0.067) mais ne transfère pas en TSTR (IC négatif). Le bootstrap par blocs
conditionné par régime passe tous les critères et est retenu par la règle pré-enregistrée.

## E02–E06 — augmentation d'entraînement (walk-forward purgé, OOS 2086 jours)
| essai | modèle | Sharpe net | t | DSR | maxDD | turnover | Sharpe ×2 | total return |
|---|---|---|---|---|---|---|---|---|
| E02 | réel pur | 0.158 | 0.38 | 0.184 | 0.787 | 1.069 | −0.457 | −0.107 |
| E03 | augmenté (bootstrap, 1:1) | 0.068 | 0.16 | 0.131 | 0.817 | 1.136 | −0.533 | −0.338 |
| E05 | réel pur, score lissé 5 j | −0.195 | −0.47 | 0.036 | 0.769 | 0.418 | −0.443 | −0.561 |
| E06 | augmenté, score lissé 5 j | −0.444 | −1.06 | 0.006 | 0.836 | 0.451 | −0.702 | −0.760 |

Références recalculées sur l'échantillon tronqué ≤ 2026-05-31 (hors essais) :
`tsmom_30` Sharpe 0.741 (t 1.77, maxDD 0.491, turnover 0.182, ×2 0.676) ; `carry_7` 0.248 ;
`random_5_5` −0.880.

Apport de l'augmentation : négatif dans les deux paires — E03 < E02 (−0.090 Sharpe) et
E06 < E05 (−0.249 Sharpe). Aucun seuil COMMON n'est atteint par un modèle augmenté
(7 conditions sur 8 échouent ; seul `random_5_5` est battu). Le lissage 5 j divise le
turnover par 2.6 (1.069 → 0.418) mais détruit le peu de signal net (Sharpe −0.195).

## E04 — stress adversaire (bootstrap conditionnel, 40 scénarios/régime, 90 j évalués)
| régime | tsmom_30 Sharpe moyen | tsmom p05 | tsmom maxDD p95 | carry_7 Sharpe moyen | carry p05 | carry maxDD p95 |
|---|---|---|---|---|---|---|
| 0 vol_lo/up | −0.08 | −2.89 | 0.39 | 1.19 | −1.61 | 0.22 |
| 1 vol_lo/down | −0.09 | −2.19 | 0.38 | 1.48 | −3.38 | 0.19 |
| 2 vol_hi/up | 0.29 | −2.29 | 0.42 | 0.51 | −2.14 | 0.23 |
| 3 vol_hi/down | **−0.97** | **−3.53** | **0.43** | 0.83 | −1.52 | 0.16 |
| poolé (160) | −0.21 | −3.05 | 0.41 | 1.01 | −2.09 | 0.21 |

Lecture : le régime 3 (vol haute × tendance baissière) est le pire pour `tsmom_30`
(Sharpe moyen −0.97, p05 −3.53, maxDD p95 0.43, 57.5 % des scénarios poolés négatifs,
retour min −47 %). `carry_7` reste positif en moyenne dans le monde bootstrap (1.01,
artefact de blocs/funding) mais sa queue est sévère (p05 −2.09, min −5.19 ; pire régime 2
vol_hi/up, p05 −2.14). Le stress quantifie donc surtout un risque de régime/tail, pas une
espérance négative de carry.

## Verdict : NO-GO
Règle : GO ssi (E03 > E02 ou E06 > E05) ET Sharpe augmenté ≥ 0.80, t ≥ 2, DSR ≥ 0.95,
maxDD < 0.25, Sharpe ×2 ≥ 0.80, bat `tsmom_30` (référence max(0.80, 0.741) = 0.80) et
`random_5_5`. Conditions échouées (E03 et E06) : `augmente_bat_reel`, `sharpe_ge_0.8`,
`t_ge_2`, `dsr_ge_0.95`, `max_dd_lt_0.25`, `sharpe_x2_ge_0.8`, `bat_tsmom_30`.
Seule `bat_random_5_5` passe. `n_trials = 6` (A5-E01…E06).

## 3 raisons de ne pas croire
1. **Le « monde synthétique » final n'est pas génératif** : le DDPM ne transfère pas (TSTR
   IC −0.017) et le WGAN-GP s'effondre ; le repli retenu est un bootstrap par blocs qui
   recopie des segments réels de 20 jours. L'échec de l'apport signale donc surtout qu'une
   quasi-duplication de données réelles n'aide pas un GBM régularisé — rien ne dit qu'un
   vrai générateur (DDPM mieux entraîné, diffusion longue, modèle de facteurs) n'aiderait pas.
2. **Le modèle supervisé de référence est faible et mal spécifié** (Sharpe 0.158, turnover
   1.07/j, 7 features prix, label J+1, 365 j de train) : il perd face à `tsmom_30` (0.741)
   et ses rendements nets sont dominés par les coûts. La comparaison E03/E02 porte sur un
   modèle qui n'est pas une stratégie crédible ; un modèle A1 correct pourrait réagir
   différemment à l'augmentation.
3. **Puissance statistique limitée** : une seule fenêtre E01 (2023 → 2024 S1 ; 346 fenêtres
   dont 15 seulement en régime 3), 5 folds précoces non augmentés (matrice dense 30 actifs
   disponible à partir de 2020-11-02), écarts d'augmentation (−0.09 et −0.25 Sharpe) jamais
   testés statistiquement, et un monde bootstrap dont les blocs de 20 j ne conservent ni la
   dérive ni la persistance de régime (d'où un `carry_7` moyen à 1.01 dans le stress, à ne
   pas lire comme une prédiction). Les hyperparamètres DDPM/WGAN ont été réglés sur une
   fenêtre de développement 2022 distincte de la fenêtre test E01, mais E01 n'a été exécuté
   qu'une fois.

## Repro
`"$PY313" -m approaches.a5_monde.run --out reports/A5.json` (PY313 = torch CUDA 2.7.1,
GTX 1660 Ti ; seed 0 ; ~3 min). Sorties : `reports/A5.json`, `reports/A5.md`,
`approaches/a5_monde/results/a5_results.json`, `approaches/a5_monde/trials.jsonl`.
Tests : `"$PY313" -m pytest approaches/a5_monde/tests -q` → 24 passed.
