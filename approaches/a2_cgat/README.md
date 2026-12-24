# A2 — CGAT : Currency Graph Attention Network

## Hypothèse
Les 25 instruments ne sont pas indépendants : ils partagent **11 devises** (9 devises FX + XAU +
XAG). Un GAT **biparti** instruments ↔ devises permet à l'information de circuler entre paires via
la devise commune (ex. EURUSD et EURGBP par EUR ; USDJPY et XAUUSD par USD), ce qu'un modèle
purement cross-section (A1) ne structure pas explicitement.

## Graphe (`src/graph.py`)
- nœuds : **25 instruments** (indices 0–24) + **11 devises** (25–35) = **36 nœuds** ;
- arêtes : instrument ↔ sa devise **base** et sa devise **quote** (XAUUSD ↔ XAU, USD ; XAGUSD ↔ XAG, USD) ;
- aucun lien instrument–instrument ni devise–devise ; self-loops ajoutés (convention GAT) ;
- les devises sont **AUD, CAD, CHF, EUR, GBP, JPY, NZD, SGD, USD, XAG, XAU**.

## Entrées (par date d'échantillonnage)
- `X` (25, F) : features 96 (1h) / 100 (4h) **z-score cross-section par date, winsorisé ±3**, NaN → 0 ;
- masque de présence `M` (métaux : trous) ;
- nœuds instruments : `Linear(F → d)` ; nœuds devises : **embeddings appris** (11 × d).

## Modèle (`src/model.py`, `src/train.py`)
- **L couches GAT denses** : `W` par tête (H têtes), score
  `e_ij = LeakyReLU(a_src·Wh_i + a_dst·Wh_j)`, softmax sur les sources autorisées par `adj`,
  agrégation, projection, dropout, LayerNorm résiduel ;
- têtes sur les nœuds instruments : **L1** (H), **L3** (H × 3 logits), **L5** (H) ;
- perte : moyenne sur les horizons de `w1·MSE(L1) + w3·CE(L3) + w5·MSE(L5)`, masquée NaN,
  `w = (1, 1, 1)` ;
- config de base : d = 32, 2 têtes, 2 couches, dropout 0.1, AdamW lr 1e-3, wd 1e-4,
  batch = 64 dates (× 25 instruments), max 10 epochs, early stopping valid (patience 3), seed 0 ;
- **12 756 paramètres** (d=32, 2 couches, 2 têtes, F=96) ; variante d=64, 4 têtes : 75 156.

## Protocole d'évaluation (identique à A1 pour comparabilité)
- `socle.walkforward.purged_folds(dates, h=max(horizons))` → **9 folds** DEV (2015→2021) :
  train 2 ans → valid 3 mois (early stopping) → test 6 mois ; purge h+2 barres ;
- échantillonnage toutes les `stride` barres (dates globales), toutes les 25 paires par date ;
- prédiction L1(h*) sur test → poids cross-section dé-moyennés, |w|₁ = 1, `ffill` ;
- coûts du juge (½ spread réel + 0,5 bp slippage), stress ×2 ;
- métriques : concat des rendements nets → Sharpe, t, DSR (n_trials cumulés du registre),
  maxDD, turnover, total, Sharpe ×2, gross Sharpe, frais.
- **G6** (passage) : mêmes seuils que G5 — Sharpe ≥ 0,80 · t ≥ 2,0 · DSR ≥ 0,95 · maxDD < 25 % ·
  Sharpe ×2 ≥ 0,80 · bat les baselines · ≥ 3 variantes/seeds conformes · ≥ 2/3 sous-périodes
  positives · turnover ≤ 1/j · reproductible · revue concordante.

## Essais pré-enregistrés (`configs.py`)
| id | TF | stride | h* | seed | d | heads | note |
|---|---|---:|---:|---:|---:|---:|---|
| A2-E01 | 1h | 24 | 24 | 0 | 32 | 2 | base 1h |
| A2-E02 | 1h | 8 | 8 | 0 | 32 | 2 | rebalance 8 barres |
| A2-E03 | 1h | 4 | 4 | 0 | 32 | 2 | rebalance 4 barres |
| A2-E04 | 1h | 24 | 24 | 0 | 64 | 4 | capacité ×2 |
| A2-E05 | 1h | 24 | 24 | 1 | 32 | 2 | seed 1 |
| A2-E06 | 1h | 24 | 24 | 2 | 32 | 2 | seed 2 |
| A2-E11 | 4h | 12 | 12 | 0 | 32 | 2 | base 4h |
| A2-E12 | 4h | 6 | 6 | 0 | 32 | 2 | rebalance 6 barres |
| A2-E13 | 4h | 2 | 2 | 0 | 32 | 2 | rebalance 2 barres |
| A2-E14 | 4h | 12 | 12 | 0 | 64 | 4 | capacité ×2 |
| A2-E15 | 4h | 12 | 12 | 1 | 32 | 2 | seed 1 |
| A2-E16 | 4h | 12 | 12 | 2 | 32 | 2 | seed 2 |

Chaque essai est pré-enregistré dans `registry/trials.jsonl` (chaîne SHA-256) avant évaluation ;
le registre continue la numérotation d'A1 (n_trials cumulés pour le DSR).

## Repro
```
.venv/Scripts/python.exe -m approaches.a2_cgat.run --trial A2-E01
.venv/Scripts/python.exe -m approaches.a2_cgat.report
```
Rapports : `reports/A2/<id>.json`, agrégat `reports/A2-CGAT.json`, synthèse `approaches/a2_cgat/REPORT.md`.
Tests : `tests/test_a2_{graph,data,model}.py`.
