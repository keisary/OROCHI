# JUGE — socle OROCHI-FX (M4)

## Moteur (`socle/engine.py`)
- Les poids `w_t` sont fixés à la clôture de la barre `t` (information ≤ t) et s'appliquent au
  rendement `t → t+1` : `close_(t+1)/close_t − 1`. Pas de position sur un instrument sans barre.
- `gross_t = Σ_i w_t,i · r_t→t+1,i` ; `fees_t = Σ_i |Δw_t,i| · (½·spread_bps_t,i + slippage) / 1e4` ;
  `net = gross − fees` (0 funding en FX). `Δw_0 = w_0`.
- `CostModel(slippage_bps=0.5, mult=1.0)` ; `CostModel(mult=2.0)` pour le stress ×2.

## Métriques (`socle/metrics.py`)
- `sharpe` annualisé (`√(6240)` en 1h, `√(1560)` en 4h), `t_stat`, `max_drawdown`, `total_return` ;
- `deflated_sharpe_ratio(returns, n_trials)` : formule Bailey & López de Prado (2014), SR périodique,
  `n_trials = 1 ⇒ SR0 = 0` ;
- `summarize()` renvoie `{sharpe, t_stat, max_drawdown, total_return, dsr, turnover, n_bars}`.

## Walk-forward purgé (`socle/walkforward.py`)
- `purged_folds(dates, h)` : train 2 ans → valid 3 mois → test 6 mois ; l'ancre avance de 6 mois
  (les tests ne se chevauchent pas) ; purge `−h−2` barres avant chaque phase (cf. `purge_last_train_pos`) ;
- sur DEV 1h : **9 folds** — fold 0 : train 2015-01-01→2016-12-29, valid 2017-01-01→2017-03-30, test 2017-04-02→2017-10-01 ; fold 8 : train 2019-01-01→2020-12-30, test 2021-04-01→2021-10-01.

## Registre (`socle/registry.py`)
- `registry/trials.jsonl` — chaîne SHA-256 : `hash = sha256(prev_hash + "|" + json_canonique)` ;
  `preregister()` ajoute, `verify_chain()` recalcule, `count_trials()` compte.
- OROCHI v2 démarre à **`n_trials = 0`** (aucune entrée). Le registre v1 (162 essais) est archivé.

## Baselines S0 (DEV ≤ 2021-12-31, rééquilibrage quotidien, sans vol-target)

### 1h

| baseline | Sharpe | t | vol ann | maxDD | total | turnover/bar | frais (bps/bar) | Sharpe ×2 | gross Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tsmom_5j | -1.58 | -4.19 | 0.042 | -0.396 | -37.6 % | 0.036 | 0.086 | -2.83 | -0.31 |
| tsmom_20j | -1.33 | -3.51 | 0.040 | -0.324 | -31.5 % | 0.026 | 0.063 | -2.29 | -0.36 |
| random_weights | -4.15 | -10.98 | 0.028 | -0.553 | -55.2 % | 0.076 | 0.173 | -7.43 | -0.23 |
| equal_weight_long | -0.85 | -2.26 | 0.034 | -0.221 | -18.9 % | 0.016 | 0.045 | -1.66 | -0.04 |

### 4h

| baseline | Sharpe | t | vol ann | maxDD | total | turnover/bar | frais (bps/bar) | Sharpe ×2 | gross Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tsmom_5j | -1.18 | -3.16 | 0.042 | -0.325 | -30.2 % | 0.107 | 0.236 | -2.05 | -0.29 |
| tsmom_20j | -0.90 | -2.42 | 0.039 | -0.241 | -23.0 % | 0.060 | 0.139 | -1.45 | -0.35 |
| random_weights | -3.94 | -10.59 | 0.027 | -0.540 | -53.9 % | 0.274 | 0.637 | -6.97 | -0.29 |
| equal_weight_long | 0.07 | 0.18 | 0.033 | -0.069 | 1.2 % | 0.001 | 0.004 | 0.05 | 0.09 |

Lecture : les TSMOM 5 j / 20 j sont **négatifs** (gross Sharpe ≈ −0,3 : sur 2015-2021 le signe du
rendement 5/20 j est légèrement contraire) ; les frais (0,06–0,17 bp/bar = 0,4–1,1 %/an) dominent une
vol de ~4 %/an → net −0,9 à −1,6. `random_weights` ≈ −4 (frais). `equal_weight_long` ≈ 0.
Référence à battre : **Sharpe net ≥ 0,80** (seuils OBJECTIVE), ces baselines étant tous ≪ 0.

## Vérifications G4 (`tests/test_socle.py`, 24 tests)
- `net = gross − frais` recalculé à la main sur jouet (poids 1 → 0, spread 2 bps, slippage 0,5) ;
- stress ×2 ⇒ frais ×2, gross inchangé ; poids nuls ⇒ rendement nul ; barre manquante ⇒ poids 0 ;
- walk-forward : 9 folds, chronologie stricte, purge `i_train.max()+h < i_valid.min()`,
  tests disjoints, `h` réduit le train de `h−1` lignes ;
- DSR ∈ [0,1], décroît avec `n_trials` ; registre : chaîne valide, altération détectée,
  hash déterministe (ordre des clés indifférent).
