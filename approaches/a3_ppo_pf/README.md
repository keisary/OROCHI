# A3 — PPO-PF : agent PPO de portefeuille (exécution open_{t+1})

## Hypothèse
Un agent **PPO** qui choisit directement un **portefeuille dollar-neutre** |w|₁ = 1 sur les 25
instruments, récompensé par le **rendement net** (open→open, coûts du juge), peut apprendre une
politique de trading qui internalise les coûts de transaction (turnover) au lieu de les subir.

## Différences avec A1/A2
- A1 (TCN) et A2 (GAT) sont **supervisés** (labels L1/L3/L5) puis convertis en portefeuille ;
- A3 est **reinforcement learning** : la politique sort directement les poids, la récompense est
  le rendement net `r_net = w·RF − Σ|Δw|·(½ spread + 0,5 bp)/1e4` ;
- **exécution décalée** : décision à la clôture de t → exécution à l'**open de t+1** → portée
  jusqu'à l'open de t+1+stride (`RF = open[t+1+stride]/open[t+1] − 1`) ; une décision toutes les
  `stride` barres.

## Données (`src/data.py`)
- `load_panel3d` (A2) : features 96/100 normalisées z cross-section ±3 (dates × 25 × F) ;
- `Steps` : pour chaque date de décision (toutes les `stride` barres) → `X` (25, F), `RF` (25,)
  rendement open→open, `SP` (25,) spread à la barre d'exécution, `mask` (présence + RF fini).

## Modèle (`src/model.py`)
- encodeur par instrument partagé `Linear(F→H) + Tanh` (H = 32, 1 couche) ;
- score `s_i = tête(h_i) + α·w_prev_i` (α = persistance apprise, init 2.0) ;
- action `z ~ N(s, σ²)` (σ scalaire apprise, `log_std` init −1.0) ;
- poids `w = tanh(z)` → centrage (dollar-neutre) → `|w|₁ = 1` → masque ;
- critique : pooling (moyenne, écart-type) des embeddings des instruments présents → `V(s)` ;
- **5 252 paramètres** (H=32, F=96) / 5 380 (F=100) ; H=64 : 14 596.

## PPO (`src/ppo.py`)
- episode = toutes les étapes du fold d'entraînement (rollout complet, une itération = un passage) ;
- GAE γ=0.99, λ=0.95 ; clipping 0.2 ; 4 epochs par itération ; Adam lr 1e-3 ; `vf_coef` 0.5 ;
  `reward_scale` 100 ; 30 itérations ; grads clips 0.5 ; `log_std ∈ [−3, 0.5]` ;
- **pas d'early stopping** (politique finale après 30 itérations, pré-enregistré).

## Évaluation (`src/evaluate.py`)
- folds `socle.walkforward.purged_folds(dates, h=max(horizons))` → 9 folds DEV ; purge h+2 barres ;
- par fold : PPO sur `i_train` (2 ans) → politique **déterministe** sur les étapes test (6 mois) ;
- rendements nets pas à pas (`episode_returns`), turnover, coûts ; stress ×2 ;
- Sharpe annualisé avec `ppy = BARS_PER_YEAR[tf] / stride` (260 en 1h stride 24 ; 130 en 4h stride 12) ;
- **G7** : mêmes seuils que G5/G6 — Sharpe ≥ 0,80 · t ≥ 2,0 · DSR ≥ 0,95 · maxDD < 25 % ·
  Sharpe ×2 ≥ 0,80 · bat les baselines · ≥ 3 variantes/seeds conformes · ≥ 2/3 sous-périodes
  positives · turnover ≤ 1/j · reproductible · revue concordante.

## Essais pré-enregistrés (`configs.py`)
| id | TF | stride | seed | hidden | iterations | note |
|---|---|---:|---:|---:|---:|---|
| A3-E01 | 1h | 24 | 0 | 32 | 30 | base 1h (1 jour) |
| A3-E02 | 1h | 8 | 0 | 32 | 30 | rebalance 8 barres |
| A3-E03 | 1h | 4 | 0 | 32 | 30 | rebalance 4 barres |
| A3-E04 | 1h | 24 | 0 | 64 | 30 | capacité ×2 |
| A3-E05 | 1h | 24 | 1 | 32 | 30 | seed 1 |
| A3-E06 | 1h | 24 | 2 | 32 | 30 | seed 2 |
| A3-E11 | 4h | 12 | 0 | 32 | 30 | base 4h (48 h) |
| A3-E12 | 4h | 6 | 0 | 32 | 30 | rebalance 6 barres |
| A3-E13 | 4h | 2 | 0 | 32 | 30 | rebalance 2 barres |
| A3-E14 | 4h | 12 | 0 | 64 | 30 | capacité ×2 |
| A3-E15 | 4h | 12 | 1 | 32 | 30 | seed 1 |
| A3-E16 | 4h | 12 | 2 | 32 | 30 | seed 2 |

## Repro
```
.venv/Scripts/python.exe -m approaches.a3_ppo_pf.run --trial A3-E01
.venv/Scripts/python.exe -m approaches.a3_ppo_pf.report
```
Rapports : `reports/A3/<id>.json`, agrégat `reports/A3-PPO-PF.json`, synthèse `approaches/a3_ppo_pf/REPORT.md`.
Tests : `tests/test_a3_{data,env,model,ppo}.py`.
