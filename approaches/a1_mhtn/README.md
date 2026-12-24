# A1 — MHTN : Multi-Horizon Temporal Network

## Hypothèse
Un TCN **causal** sur les features normalisées (fenêtre T) peut prédire simultanément, pour les
4 horizons du TF, les trois cibles **L1** (rendement normalisé), **L3** (triple-barrière, 3 classes)
et **L5** (log-vol futures). Signal de trading = prédiction **L1** de l'horizon `h*`, agrégée en
cross-section en portefeuille dollar-neutre.

## Entrées (par date d'échantillonnage)
- features 96 (1h) / 100 (4h), **z-score cross-section par date**, winsorisé ±3, NaN → 0
  (`src/dataset.py: load_panel`) ;
- fenêtre de `T` barres se terminant à t : `[t−T+1 … t]` (causale, testée) ;
- échantillonnage : dates globales espacées de `stride` barres ; toutes les (date, symbole)
  présentes avec ≥ T barres d'historique.

## Cibles (`labels/fx_labels.py`)
| cible | transformation |
|---|---|
| L1 `l1_h` | winsorisé ±3 |
| L3 `l3_h` | classes {−1 → 0, 0 → 1, +1 → 2} (NaN → −1, masqué) |
| L5 `l5_h` | standardisé par moyenne/écart du **train du fold** (par horizon), winsorisé ±3 |

## Modèle (`src/model.py`, `src/train.py`)
- TCN : blocs résiduels — conv1d causale (k=3, dilations 1, 2, 4), BatchNorm, ReLU, dropout 0.1,
  C = 16 canaux ; sortie = représentation à la dernière barre t ;
- 12 têtes linéaires : L1 (1), L3 (3 logits), L5 (1) par horizon ;
- perte = moyenne sur les horizons de `w1·MSE(L1) + w3·CE(L3) + w5·MSE(L5)`, masquée sur NaN,
  `w = (1, 1, 1)` ;
- AdamW lr 1e-3, wd 1e-4, batch 256, max 6 epochs, early stopping sur la perte de validation
  (patience 2), seed 0 (→ **8 180 paramètres** en 1h, F=96, C=16 ; 8 436 en 4h, F=100 ; la valeur 19 412 correspond à une variante C=32 non utilisée).

## Protocole d'évaluation (walk-forward purgé)
- `socle.walkforward.purged_folds(dates, h=max(horizons))` → **9 folds** sur DEV (2015→2021) ;
  fold k : train 2 ans → valid 3 mois (early stopping) → test 6 mois ; purge h+2 barres entre phases ;
- prédiction sur les dates de test (stride) → score L1(h*) → poids cross-section dé-moyennés,
  |w|₁ = 1, portés par `ffill` jusqu'à la date d'échantillonnage suivante ;
- coûts du juge `CostModel(slippage 0,5 bp + ½ spread réel)`, stress ×2 ;
- métriques : concat des rendements nets des 9 fenêtres test → Sharpe annualisé, t, DSR (n_trials
  cumulés du registre), maxDD, turnover, total, Sharpe ×2.
- **G5** (passage) : Sharpe ≥ 0,80 · t ≥ 2,0 · DSR ≥ 0,95 · maxDD < 25 % · Sharpe ×2 ≥ 0,80 ·
  bat les baselines · ≥ 3 variantes/seeds conformes · ≥ 2/3 sous-périodes positives · turnover ≤ 1/j ·
  reproductible · revue concordante.

## Essais pré-enregistrés (`configs.py`)
| id | TF | T | stride | h* | seed | note |
|---|---|---:|---:|---:|---:|---|
| A1-E01 | 1h | 24 | 24 | 24 | 0 | base 1h, T=1 jour, rebalance 24 barres |
| A1-E02 | 1h | 24 | 8 | 8 | 0 | 1h, T=1 jour, rebalance 8 barres |
| A1-E03 | 1h | 24 | 4 | 4 | 0 | 1h, T=1 jour, rebalance 4 barres |
| A1-E04 | 1h | 48 | 24 | 24 | 0 | 1h, T=2 jours, rebalance 24 barres |
| A1-E05 | 1h | 24 | 24 | 24 | 1 | A1-E01 seed 1 |
| A1-E06 | 1h | 24 | 24 | 24 | 2 | A1-E01 seed 2 |
| A1-E11 | 4h | 12 | 12 | 12 | 0 | base 4h, T=2 jours, rebalance 12 barres (48 h) |
| A1-E12 | 4h | 12 | 6 | 6 | 0 | 4h, T=2 jours, rebalance 6 barres (24 h) |
| A1-E13 | 4h | 12 | 2 | 2 | 0 | 4h, T=2 jours, rebalance 2 barres (8 h) |
| A1-E14 | 4h | 24 | 12 | 12 | 0 | 4h, T=4 jours, rebalance 12 barres |
| A1-E15 | 4h | 12 | 12 | 12 | 1 | A1-E11 seed 1 |
| A1-E16 | 4h | 12 | 12 | 12 | 2 | A1-E11 seed 2 |

Chaque essai est **pré-enregistré** dans `registry/trials.jsonl` (chaîne SHA-256) au moment du
lancement, avant l'évaluation.

## Repro
```
.venv/Scripts/python.exe -m approaches.a1_mhtn.run --trial A1-E01
```
`.venv/` = Python 3.13 + torch 2.16.0+cpu, numpy 2.5.5, pandas 3.1.2, pyarrow, scipy 1.18.1,
scikit-learn 1.10.0, pytest.
Rapports : `reports/A1/<id>.json`, agrégat `reports/A1-MHTN.json`.
Tests : `tests/test_a1_data.py` (sans torch), `tests/test_a1_model.py` (torch, skip sinon).
