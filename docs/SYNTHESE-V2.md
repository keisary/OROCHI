# OROCHI v2 — synthèse complète du projet

*Document de référence — état au 2026-12-24. Rédigé pour qu'un humain ou une IA comprenne
l'intégralité du travail sans lire le dépôt. Chaque chiffre est traçable dans
`reports/` ou `docs/` (voir §11).*

---

## 0. Lecture rapide (TL;DR)

- **But** : un système de trading **100 % IA** sur **FX + métaux** (25 instruments, TF **1h et 4h**,
  horizon 1 h → 48 h), **net de coûts**, validé **hors échantillon** avec des seuils écrits d'avance.
- **Fait** : 8 étapes M0→M7 — données (M1), 96/100 features (M2), labels L1/L3/L5 (M3),
  juge + baselines (M4), puis **3 approches IA** : **A1 MHTN** (TCN multi-horizons), **A2 CGAT**
  (GAT biparti devises ↔ paires), **A3 PPO-PF** (PPO portefeuille) — M5, M6, M7.
- **Résultat** : **35 essais pré-enregistrés** (registre SHA-256), **0** ne passe les seuils.
  Meilleur Sharpe net : A1 **0,09**, A2 **0,36**, A3 **−0,02** (seuil 0,80). **Aucun candidat →
  hold-out (2022→2026) jamais ouvert.**
- **Constat** : aucune compétence directionnelle hors échantillon n'a été trouvée (corrélation
  prédiction/réalité ≈ 0 ; classe L3 majoritaire = prédiction). Le brut (avant coûts) est déjà
  ≈ 0 ; les coûts rendent le net négatif.
- **Ce qui reste** : le bilan final (M8) ; l'analyse critique des causes est au §9.

| chiffre | valeur |
|---|---|
| instruments | 25 (23 paires FX + XAUUSD + XAGUSD) |
| périodes | 1h : 1 856 977 lignes · 4h : 481 699 lignes (2015-01-01 → 2026-12-18) |
| DEV / HOLDOUT | DEV ≤ 2021-12-31 (43 675 dates 1h, 11 278 dates 4h) · HOLDOUT 2022-01-01 → 2026-12-18 (jamais lu) |
| features | 96 (1h) / 100 (4h), toutes causales (test Δ futur = 0 exact) |
| labels | L1, L1cs, L3, L5 × 4 horizons par TF (16 colonnes) |
| folds walk-forward | 9 (train 2 ans / valid 3 mois / test 6 mois, purge h+2) |
| essais | 35 pré-enregistrés (A1 : 11 exécutés ; A2 : 12 ; A3 : 12) |
| seuils de passage | Sharpe ≥ 0,80 · t ≥ 2,0 · DSR ≥ 0,95 · maxDD < 25 % · Sharpe ×2 ≥ 0,80 · ≥3 variantes conformes · ≥2/3 sous-périodes positives |
| tests | 131 passés (interpréteur `.venv` avec torch) ; 108 passés + 4 skip (python Hermes sans torch) |
| hold-out | **jamais ouvert** |

---

## 1. Le cadre (docs/OBJECTIVE.md, docs/ROADMAP.md)

### 1.1 L'objectif
Gagner de l'argent avec un système **systématique** d'**IA** (modèles entraînés — les règles
statistiques pures ne comptent pas comme approche), **net de coûts**, **hors échantillon**.
Succès = un essai pré-enregistré qui passe **tous** les seuils sur la période DEV en walk-forward,
puis confirmation sur un hold-out ouvert **une seule fois**.

### 1.2 Le périmètre figé
| élément | valeur |
|---|---|
| marché | FX (23 paires) + métaux XAUUSD, XAGUSD = **25 instruments** |
| TF | **1h** et **4h** (le 1d est couvert par un autre projet) |
| horizon | labels h ∈ {1,4,8,24} barres en 1h (1 h → 24 h) ; {1,2,6,12} en 4h (4 h → 48 h) |
| split | DEV ≤ 2021-12-31 · HOLDOUT 2022-01-01 → 2026-12-18 |
| approches (3) | **A1 MHTN** (temporel) · **A2 CGAT** (graphe devises) · **A3 PPO-PF** (RL) |
| découpage | 5 ans de hold-out (2022→2026) : t ≈ Sharpe × √5, lisible |

### 1.3 Les portes (gates) — critère de sortie de chaque étape
- **G1 — Données** : 25 instruments ; ≥ 99 % des barres attendues sur DEV (métaux ≥ 94 %) ;
  spread > 0 partout ; DEV tronqué à 2021-12-31.
- **G2 — Features** : perturbation du futur ⇒ Δ = 0 exact ; ≥ 20 tests ; calcul < 5 min ;
  `docs/FEATURES.md`.
- **G3 — Labels** : label exact sur jouet ; L3 vérifié cas par cas ; purge/embargo = h (+1) ;
  distribution documentée.
- **G4 — Juge** : net = gross − frais vérifié à la main ; walk-forward purgé (train 2 ans /
  valid 3 mois / test 6 mois) ; baselines S0 ; registre SHA-256 qui démarre à n_trials = 0.
- **G5/G6/G7 — Approches** : un essai **pré-enregistré** passe **tous** les seuils :
  Sharpe net ≥ 0,80 · t ≥ 2,0 · **DSR (n_trials cumulés) ≥ 0,95** · maxDD < 25 % · Sharpe ×2 ≥ 0,80 ·
  bat les baselines · ≥ 3 variantes/seeds conformes · ≥ 2/3 sous-périodes positives ·
  turnover ≤ 1,0/jour · reproductible · revue concordante. Sinon ≤ 20 essais → **NO-GO**.
- **G8 — Hold-out** : ouvert une seule fois pour un candidat unique ; CONFIRMÉ si Sharpe > 0 et
  total > 0 ; FORT si Sharpe ≥ 0,8 ; ÉCHEC sinon. **Aucun candidat → jamais ouvert → bilan NO-GO.**

### 1.4 Les règles du jeu (tenues de bout en bout)
- **Pré-enregistrement** : chaque essai est écrit dans `registry/trials.jsonl` (chaîne de hachage
  SHA-256 : `hash = sha256(prev_hash + "|" + json_canonique)`) **avant** son évaluation ;
  `verify_chain` et `count_trials` (n_trials) sont utilisés par le DSR.
- **Hold-out jamais lu** : tous les scripts d'approche tronquent à `DEV_END`
  (`socle/config.py`) — vérifié par grep sur A1/A2/A3.
- **Métriques robustes au multiple testing** : DSR de Bailey & López de Prado (déflation par
  n_trials) ; seuils exigeants ; walk-forward purgé (pas de fuite).
- **Repro** : seeds fixées, même seed → mêmes métriques (rejeu vérifié : A1-E11 rejoué 2× → JSON
  identique ; A2/A3 déterministes aussi).

---

## 2. Les données (M1) — `tools/build_panels.py`, `tools/qa_panels.py`

- **Source** : barres **Dukascopy** téléchargées via `D:/SKULD/scripts/download_data.py`
  (bid+ask, OHLCV tick) → `D:/SKULD/data/bars/<tf>/<CODE>/{bid,ask}.parquet`.
- **Construction** : jointure inner bid/ask ; prix **mid = (bid+ask)/2** pour OHLC ;
  `volume` = volume bid ; `spread = ask_close − bid_close` ; `spread_bps = spread/close×1e4` ;
  **barres à spread ≤ 0 supprimées** (1 barre 1h). Colonnes du panneau :
  `ts, symbol, open, high, low, close, volume, bid_close, ask_close, spread, spread_bps`.
- **Périodes** : 2015-01-01 → 2026-12-18. Le **4h Dukascopy avant 2015 est écarté**
  (données dégradées : zero-range 5–25 %, 15–24 instruments seulement, spreads ≤ 0).
- **QA (G1)** : couverture DEV 99,86–99,96 % (paires), XAU 95,0 %, XAG 94,7 % (pause quotidienne
  ~21–22 h UTC) ; 0 doublon ; 0 NaN sur OHLC ; spreads médians : EURUSD 0,28 bp · USDJPY 0,35 ·
  EURJPY 0,57 · GBPUSD 0,69 · USDCAD 0,88 · EURGBP 1,06 · GBPJPY 1,08 · EURNZD 2,05 ·
  XAUUSD 1,96 · **XAGUSD 13,6** ; p95 jusqu'à 24 (XAG).
- **Sorties** : `data/panels/fx_1h.parquet` (1 856 977 l.), `fx_4h.parquet` (481 699 l.) ;
  `reports/DATA_QUALITY.md|json` ; 12 tests (`tests/test_panels.py`).

---

## 3. Les features (M2) — `features/fx_features.py` → `docs/FEATURES.md`

**96 features en 1h, 100 en 4h**, toutes **causales** (les fenêtres s'arrêtent à t), 6 familles :

| famille | contenu (fenêtres 1h ; 4h adaptées) |
|---|---|
| momentum/tendance | `ret_k` (k = 1,2,4,8,12,24,48,72,168,336,720), `mom_sharpe_{4,24,168}`, `ma_gap_W`, `ma_slope_W` (W = 24,96,168,720), `boll_z_W`, `bb_pos_W`, `dd_W`, `rsi_14` |
| volatilité/range | `vol_W` (12,24,48,96,168), `vol_ratio`, `atr_norm`, `parkinson_{24,168}`, `gk_{24,168}`, `skew_W`, `kurt_W`, `tail_max_W`, `range_{24,168}`, `bar_range`, `gap`, `vol_of_vol`, `vol_z_1y` |
| microstructure | `spread_bps` (feature), `spread_med_24`, `spread_z_168`, `ticks`, `tickvol_z`, `tickvol_rel`, `amihud`, `kyle`, `spread_vol_corr` |
| temps/session | `hod_sin`, `hod_cos`, `dow_1..4`, `sess_asia/london/ny/overlap`, `hours_from_week_open`, `hours_to_week_close`, `is_last_bar_week`, `is_first_bar_week`, `is_rollover`, `month_end_flag` |
| cross-section/devises | `cs_rank_ret_k`, `cs_z_ret_k`, `cs_dispersion_k` (k=4,24,168), `usd_strength_k`, `base_strength_k`, `quote_strength_k`, `strength_diff_k` (k=24,168), `beta_cs`, `corr_xau` |
| multi-échelle 1h→4h (4h seulement) | `h1_ret_max`, `h1_ret_min`, `h1_vol`, `h1_close_pos`, `h1_volume_share`, `h1_session` |

- **Normalisation (convention pour les modèles)** : z-score **par date en cross-section**,
  winsorisé **±3**, NaN → 0 (appliquée dans les datasets A1/A2/A3, pas dans le parquet).
- **NaN** : ≈ 0,5 % global (warm-up) ; `strength*` NaN structurel pour XAU/XAG (~7,8 %) ;
  `corr_xau` ~4,7 % — aucune interpolation.
- **Test clé** : perturbation du futur (prix ×1,7, volume ×5, spread ×2,5) ⇒ **Δ = 0 exact** ;
  suppression des lignes futures ⇒ mêmes features.
- Volume : 40,2 s (1h, 545 Mo) + 9,7 s (4h, 164 Mo) → `data/features/fx_{1h,4h}_features.parquet`.
- Tests : 23 (`tests/test_features.py`) — dont cohérence temporelle (sessions, flags).

---

## 4. Les labels (M3) — `labels/fx_labels.py` → `docs/LABELS.md`

Pour chaque instrument, sur **sa propre séquence de barres** (gère les trous des métaux) :

| code | formule | interprétation |
|---|---|---|
| **L1** `l1_h` | r_{t,h} / (σ_t√h), r_{t,h}=close_{t+h}/close_t−1, σ_t = std des rendements 1 barre sur 96 (1h) / 24 (4h) | rendement forward normalisé |
| **L1cs** `l1cs_h` | L1 − moyenne cross-section par date | variante dollar-neutre |
| **L3** `l3_h` | **triple-barrière** : barrières close_t(1±1,5σ_t√h) ; +1 si haute touchée d'abord, −1 si basse, **0** sinon (timeout ou barre ambiguë) | 3 classes |
| **L5** `l5_h` | log√( (1/h)·Σ_{j=1..h} ret1_{t+j}² ) | log-vol réalisée future |

- **Horizons** : 1h → {1, 4, 8, 24} ; 4h → {1, 2, 6, 12} (8 couples TF × h).
- **Purge** : `purge_last_train_pos(p, h) = p − h − 2` (fin du label strictement avant la phase
  suivante + 1 barre de marge) ; sous-échantillonnage 1 label / h barres (convention).
- **Distribution (tout l'échantillon)** :

| TF | h | L3 +1 | L3 −1 | L3 0 | NaN | std(L1) | moy(L5) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1h | 1 | 11,5 % | 11,7 % | 76,6 % | 0,13 % | 3,95 | −7,78 |
| 1h | 4 | 12,0 % | 12,5 % | 75,4 % | 0,13 % | 3,77 | −7,23 |
| 1h | 8 | 12,5 % | 13,0 % | 74,4 % | 0,14 % | 3,62 | −7,11 |
| 1h | 24 | 13,6 % | 13,9 % | 72,4 % | 0,16 % | 3,67 | −6,97 |
| 4h | 1 | 13,1 % | 13,6 % | 73,2 % | 0,13 % | 4,87 | −7,09 |
| 4h | 2 | 13,9 % | 14,4 % | 71,5 % | 0,13 % | 4,54 | −6,71 |
| 4h | 6 | 15,5 % | 15,8 % | 68,6 % | 0,16 % | 5,08 | −6,41 |
| 4h | 12 | 16,0 % | 16,2 % | 67,7 % | 0,19 % | 5,06 | −6,33 |

  → classes L3 déséquilibrées (~75 % de 0), std(L1) ≈ 3,7–5 (queues épaisses).
- Sorties : `data/labels/fx_{1h,4h}_labels.parquet` (16 colonnes) ; `reports/LABELS_STATS.json` ;
  16 tests (L1/L5 recalculés à la main, L3 cas par cas, purge, parquet).

---

## 5. Le juge (M4) — `socle/` → `docs/JUDGE.md`

- **Moteur** (`socle/engine.py`) : poids `w_t` fixés à la clôture de t (information ≤ t),
  appliqués au rendement `close_(t+1)/close_t − 1` ; `gross = Σ w·r` ;
  `fees = Σ|Δw|·(½ spread_bps + slippage)/1e4` ; `net = gross − fees` ; `Δw_0 = w_0` ;
  pas de funding en FX. `CostModel(slippage_bps=0.5, mult=1.0)` ; **stress ×2** = spread et
  slippage ×2.
- **Walk-forward purgé** (`socle/walkforward.py`) : `purged_folds(dates, h=max(horizons))` —
  train 2 ans → valid 3 mois → test 6 mois ; ancre +6 mois ; purge `−h−2` barres ;
  **9 folds** sur DEV (fold 0 : train 2015-01→2016-12, valid 2017-01→2017-03, test
  2017-04→2017-10 ; fold 8 : test 2021-04→2021-10). Les fenêtres test sont contiguës.
- **Métriques** (`socle/metrics.py`) : Sharpe annualisé (√6240 en 1h, √1560 en 4h), t-stat,
  maxDD, total, turnover moyen, **DSR** (Bailey & López de Prado 2014, `n_trials` = compteur
  du registre), gross Sharpe, frais en bps.
- **Registre** (`socle/registry.py`) : `registry/trials.jsonl`, chaîne SHA-256,
  `preregister` / `verify_chain` / `count_trials` — **35 entrées** à ce jour (0 au départ).
- **Baselines S0** (`tools/run_baselines.py` → `reports/S0-baselines.md`) — DEV, rééquilibrage
  quotidien, dollar-neutres, mêmes coûts (le Sharpe est invariant à l'échelle, pas de vol-target) :

| TF | baseline | Sharpe | t | maxDD | total | turnover/bar | frais bps/bar | ×2 | gross |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1h | tsmom_5j | −1,58 | −4,19 | −0,396 | −37,6 % | 0,036 | 0,086 | −2,83 | −0,31 |
| 1h | tsmom_20j | −1,33 | −3,51 | −0,324 | −31,5 % | 0,026 | 0,063 | −2,29 | −0,36 |
| 1h | random_weights | −4,15 | −10,98 | −0,553 | −55,2 % | 0,076 | 0,173 | −7,43 | −0,23 |
| 1h | equal_weight_long | −0,85 | −2,26 | −0,221 | −18,9 % | 0,016 | 0,045 | −1,66 | −0,04 |
| 4h | tsmom_5j | −1,18 | −3,16 | −0,325 | −30,2 % | 0,107 | 0,236 | −2,05 | −0,29 |
| 4h | tsmom_20j | −0,90 | −2,42 | −0,241 | −23,0 % | 0,060 | 0,139 | −1,45 | −0,35 |
| 4h | random_weights | −3,94 | −10,59 | −0,540 | −53,9 % | 0,274 | 0,637 | −6,97 | −0,29 |
| 4h | equal_weight_long | 0,07 | 0,18 | −0,069 | +1,2 % | 0,001 | 0,004 | 0,05 | 0,09 |

  → **tous les baselines sont négatifs** sauf equal_weight 4h (≈ 0) : le signe du rendement
  5/20 j est légèrement contraire en 2015-2021 et les frais dominent.
- Tests : 24 (`tests/test_socle.py`).

---

## 6. Approche A1 — MHTN (Multi-Horizon Temporal Network) · `approaches/a1_mhtn/`

**Idée** : un **TCN causal** (convolutions dilatées) lit les **T dernières barres** des features
normalisées (25 instruments × F), produit une représentation à t, et **4 horizons × 3 têtes**
prédisent simultanément **L1** (régression), **L3** (3 classes), **L5** (régression) — le signal
de trading = la prédiction L1 de l'horizon h*.

- **Entrées** : X (dates, 25, F) z-score cross-section ±3 ; fenêtre causale `[t−T+1 … t]`.
- **Modèle** : blocs résiduels TCN (conv1d causale k=3, dilations 1-2-4, BN, ReLU, dropout 0,1,
  C = 16) → tête partagée (dernière barre) → 12 têtes linéaires (L1 : 1, L3 : 3 logits, L5 : 1).
  **8 180 paramètres** (F=96, C=16) / 8 436 (F=100).
- **Perte** : moyenne sur les horizons de `w1·MSE(L1) + w3·CE(L3) + w5·MSE(L5)`, masquée sur NaN
  (w = (1,1,1)) ; L1 winsorisé ±3, L5 standardisé par les stats du train du fold.
- **Entraînement** : AdamW lr 1e-3, wd 1e-4, batch 256, max 6 epochs, early stopping valid
  (patience 2), seed 0 (seed 1/2 pour E05/E06).
- **Portefeuille** : score = L1 prédit(h*) → dé-moyenné cross-section → |w|₁ = 1 → `ffill` entre
  échantillons → backtest juge (close→close, coûts, ×2).
- **Essais (pré-enregistrés, 12 ; 11 exécutés — E03 non lancé)** :

| id | TF | T | stride | h* | seed | Sharpe | t | DSR | maxDD | total | ×2 | turnover/bar | vol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-E01 | 1h | 24 | 24 | 24 | 0 | -0.78 | -1.66 | 0.048 | -0.184 | -15.2 % | -2.22 | 0.055 | 0.045 |
| A1-E02 | 1h | 24 | 8 | 8 | 0 | -3.80 | -8.06 | 0.000 | -0.466 | -46.5 % | -7.54 | 0.136 | 0.036 |
| A1-E04 | 1h | 48 | 24 | 24 | 0 | -1.03 | -2.18 | 0.000 | -0.198 | -18.8 % | -2.51 | 0.055 | 0.044 |
| A1-E05 | 1h | 24 | 24 | 24 | 1 | -1.60 | -3.40 | 0.000 | -0.297 | -27.2 % | -3.11 | 0.056 | 0.044 |
| A1-E06 | 1h | 24 | 24 | 24 | 2 | -1.38 | -2.92 | 0.000 | -0.241 | -21.9 % | -3.05 | 0.058 | 0.039 |
| A1-E11 | 4h | 12 | 12 | 12 | 0 | -1.32 | -2.86 | 0.000 | -0.213 | -20.8 % | -2.08 | 0.107 | 0.037 |
| A1-E12 | 4h | 12 | 6 | 6 | 0 | -1.31 | -2.83 | 0.000 | -0.215 | -20.2 % | -2.76 | 0.207 | 0.037 |
| A1-E13 | 4h | 12 | 2 | 2 | 0 | -2.41 | -5.20 | 0.000 | -0.376 | -37.0 % | -5.54 | 0.500 | 0.041 |
| A1-E14 | 4h | 24 | 12 | 12 | 0 | -1.30 | -2.80 | 0.000 | -0.211 | -19.6 % | -2.08 | 0.108 | 0.036 |
| A1-E15 | 4h | 12 | 12 | 12 | 1 | -0.07 | -0.14 | 0.074 | -0.074 | -1.7 % | -0.81 | 0.107 | 0.041 |
| A1-E16 | 4h | 12 | 12 | 12 | 2 | 0.09 | 0.19 | 0.116 | -0.101 | 1.3 % | -0.63 | 0.105 | 0.038 |

- **Verdict** : **NO-GO** (G5 FAIL). Meilleur : A1-E16 **0,09**. Moyenne des 11 Sharpe : ≈ −1,36.
- **Diagnostic fold 0 (E01)** : corr(pred L1, vrai) = −0,025 / +0,011 / +0,025 / −0,036 (h=1/4/8/24) ;
  R² < 0 ; exactitude L3 = classe majoritaire (0,898/0,836/0,871/0,740) → **aucune compétence**.
  La perte de validation baisse (3,69 → 2,17) grâce à **L5** (vol clustering), pas à L1.
- Rejeu : A1-E11 rejoué → métriques identiques.

---

## 7. Approche A2 — CGAT (Currency Graph Attention Network) · `approaches/a2_cgat/`

**Idée** : les 25 instruments partagent **11 devises** (9 FX + XAU + XAG) ; un **GAT biparti**
instruments ↔ devises fait circuler l'information via les devises communes ; les nœuds devises
sont des **embeddings appris**, les nœuds instruments des projections des features.

- **Graphe** (`src/graph.py`) : 25 nœuds instruments + 11 devises = **36 nœuds** ; arêtes
  instrument ↔ (base, quote) + self-loops ; aucun instrument–instrument ni devise–devise.
- **Données** (`src/dataset.py`) : tenseur (D, 25, F) z-score ±3 + masque de présence.
- **Modèle** (`src/model.py`) : 2 couches GAT denses (d = 32, 2 têtes, LeakyReLU 0,2, softmax
  sur sources autorisées, dropout 0,1, LayerNorm résiduel) → têtes instruments L1 (H), L3 (H×3),
  L5 (H) ; ~12 756 paramètres.
- **Entraînement** : identique à A1 (même perte, AdamW, batch 64 dates = 1600 lignes, max 10
  epochs, early stopping patience 3).
- **Essais (12, tous exécutés)** :

| id | TF | stride | h* | seed | d | heads | Sharpe | t | DSR | maxDD | total | ×2 | turnover/bar | vol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A2-E01 | 1h | 24 | 24 | 0 | 32 | 2 | -1.53 | -3.24 | 0.000 | -0.234 | -22.6 % | -2.92 | 0.050 | 0.037 |
| A2-E02 | 1h | 8 | 8 | 0 | 32 | 2 | -2.98 | -6.31 | 0.000 | -0.398 | -39.8 % | -6.01 | 0.116 | 0.038 |
| A2-E03 | 1h | 4 | 4 | 0 | 32 | 2 | -4.64 | -9.83 | 0.000 | -0.582 | -57.6 % | -10.35 | 0.249 | 0.041 |
| A2-E04 | 1h | 24 | 24 | 0 | 64 | 4 | -1.53 | -3.23 | 0.000 | -0.260 | -24.3 % | -2.81 | 0.049 | 0.040 |
| A2-E05 | 1h | 24 | 24 | 1 | 32 | 2 | -1.58 | -3.34 | 0.000 | -0.254 | -24.7 % | -2.92 | 0.050 | 0.040 |
| A2-E06 | 1h | 24 | 24 | 2 | 32 | 2 | -1.26 | -2.67 | 0.000 | -0.211 | -20.2 % | -2.59 | 0.049 | 0.039 |
| A2-E11 | 4h | 12 | 12 | 0 | 32 | 2 | 0.36 | 0.77 | 0.139 | -0.060 | 6.2 % | -0.27 | 0.098 | 0.038 |
| A2-E12 | 4h | 6 | 6 | 0 | 32 | 2 | -1.09 | -2.34 | 0.000 | -0.193 | -16.6 % | -2.39 | 0.194 | 0.035 |
| A2-E13 | 4h | 2 | 2 | 0 | 32 | 2 | -3.54 | -7.63 | 0.000 | -0.466 | -46.3 % | -6.89 | 0.508 | 0.038 |
| A2-E14 | 4h | 12 | 12 | 0 | 64 | 4 | -0.40 | -0.86 | 0.003 | -0.131 | -7.3 % | -1.05 | 0.100 | 0.039 |
| A2-E15 | 4h | 12 | 12 | 1 | 32 | 2 | -0.43 | -0.93 | 0.002 | -0.107 | -7.2 % | -1.13 | 0.099 | 0.036 |
| A2-E16 | 4h | 12 | 12 | 2 | 32 | 2 | -0.68 | -1.46 | 0.000 | -0.135 | -10.1 % | -1.36 | 0.093 | 0.033 |

- **Verdict** : **NO-GO** (G6 FAIL). Meilleur : A2-E11 **0,36** (gross 0,99 ; t 0,77).
- **Diagnostic fold 0 (E01)** : corr = +0,010 / +0,003 / −0,001 / −0,007 ; L3 = classe majoritaire.
- **Lecture** : gross Sharpe positif dans certains essais (E03 1,40, E11 0,99) mais **non
  significatifs** (t < 2, DSR ≤ 0,14) et détruits par les frais (0,15–0,40 bps/bar) ; variabilité
  inter-seed forte (E11 seed0 0,36 / seed1 −0,43 / seed2 −0,68).

---

## 8. Approche A3 — PPO-PF (PPO portefeuille) · `approaches/a3_ppo_pf/`

**Idée** : **apprentissage par renforcement** — l'agent choisit directement le portefeuille
dollar-neutre |w|₁ = 1, récompensé par le **rendement net** (coûts inclus), avec **exécution
open_{t+1}** (décision à la clôture t → exécution à l'open de t+1 → sortie open de t+1+stride).

- **Données** (`src/data.py`) : `Steps` = étapes de décision toutes les `stride` barres :
  X (K,25,F), RF = open[t+1+stride]/open[t+1] − 1, SP = spread à la barre d'exécution, mask.
- **Modèle** (`src/model.py`) : acteur-critique — encodeur partagé par instrument
  Linear(F→32)+Tanh, score = tête(h) + **α·w_prev** (persistance apprise, init 2,0), action
  z ~ N(score, σ²), poids = tanh(z) → centrage → |w|₁ = 1 → masque ; critique poolé
  (moyenne, écart-type) ; 5 252 paramètres (F=96, H=32) / 5 380 (F=100).
- **PPO** (`src/ppo.py`) : épisode = toutes les étapes du fold d'entraînement (rollout complet) ;
  GAE γ 0,99 λ 0,95 ; clip 0,2 ; 4 epochs/itération ; Adam 1e-3 ; 30 itérations ; pas d'early
  stopping ; reward_scale 100 ; σ et α apprises.
- **Évaluation** : politique **déterministe** sur le test ; Sharpe annualisé avec
  `ppy = bars_par_an / stride` (260 en 1h stride 24 ; 130 en 4h stride 12).
- **Essais (12, tous exécutés)** :

| id | TF | stride | seed | hidden | Sharpe | t | DSR | maxDD | total | ×2 | turnover/step | vol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3-E01 | 1h | 24 | 0 | 32 | -1.79 | -3.80 | 0.000 | -0.277 | -27.0 % | -2.52 | 0.583 | 0.039 |
| A3-E02 | 1h | 8 | 0 | 32 | -2.51 | -5.32 | 0.000 | -0.376 | -36.8 % | -4.33 | 0.485 | 0.040 |
| A3-E03 | 1h | 4 | 0 | 32 | -3.48 | -7.38 | 0.000 | -0.466 | -46.4 % | -6.24 | 0.401 | 0.040 |
| A3-E04 | 1h | 24 | 0 | 64 | -1.27 | -2.69 | 0.000 | -0.206 | -19.7 % | -2.30 | 0.884 | 0.038 |
| A3-E05 | 1h | 24 | 1 | 32 | -0.34 | -0.72 | 0.003 | -0.094 | -6.7 % | -1.12 | 0.706 | 0.043 |
| A3-E06 | 1h | 24 | 2 | 32 | -0.79 | -1.67 | 0.001 | -0.189 | -14.2 % | -1.53 | 0.671 | 0.042 |
| A3-E11 | 4h | 12 | 0 | 32 | -1.06 | -2.28 | 0.000 | -0.188 | -17.7 % | -1.44 | 0.740 | 0.039 |
| A3-E12 | 4h | 6 | 0 | 32 | -1.07 | -2.32 | 0.000 | -0.191 | -17.6 % | -1.76 | 0.635 | 0.038 |
| A3-E13 | 4h | 2 | 0 | 32 | -1.90 | -4.10 | 0.000 | -0.281 | -27.9 % | -3.50 | 0.474 | 0.037 |
| A3-E14 | 4h | 12 | 0 | 64 | -0.36 | -0.78 | 0.002 | -0.085 | -6.4 % | -0.81 | 0.827 | 0.037 |
| A3-E15 | 4h | 12 | 1 | 32 | -0.02 | -0.04 | 0.015 | -0.108 | -0.7 % | -0.46 | 0.847 | 0.040 |
| A3-E16 | 4h | 12 | 2 | 32 | -0.75 | -1.62 | 0.000 | -0.145 | -13.0 % | -1.14 | 0.743 | 0.039 |

- **Verdict** : **NO-GO** (G7 FAIL). Meilleur : A3-E15 **−0,02** (t −0,04). **Aucun** essai positif.
- **Lecture** : gross ≈ 0 ; turnover 0,4–0,9 par décision → frais 0,7–1,5 bps/étape ; l'agent
  **n'apprend pas à réduire le turnover** (α reste ≈ 1,96–2,0, σ ≈ 0,36) ; PPO n'apprend pas
  de politique (récompense moyenne ≈ 0).

---

## 9. Pourquoi les approches échouent — analyse critique

> Question posée : avant de conclure à l'échec, examiner **quatre causes** possibles :
> (1) données insuffisantes, (2) features incorrectes, (3) labels mal faits, (4) calibration /
> implémentation. Ce § rassemble les **preuves** disponibles et **ce qui n'a pas été testé**.

### 9.1 Les données sont-elles insuffisantes ou incomplètes ?
**Volume** : 1h = 1,05 M lignes DEV (43 675 dates × 25), 4h = 0,28 M — largement suffisant en
nombre d'observations ; 7 ans de DEV. La **qualité** est bonne (G1 : couverture ≥ 94,7 %,
0 doublon, spreads réels).
**Mais l'information est limitée** : les données sont uniquement **OHLCV + spread** de barres
Dukascopy. Il manque : carnet d'ordres / flux, **taux d'intérêt (carry)**, positionnement
(CFTC COT), macro/news, données de liquidité interbancaire. Or en FX les facteurs documentés
(carry, momentum long terme, value) sont **lents** (mois/ans) — pas des horizons 1h–48h.
Le FX intraday est un marché extrêmement efficient ; la littérature de microstructure trouve des
effets à l'échelle secondes–minutes, avec des coûts non franchissables pour un compte retail.
**Verdict partiel** : l'échantillon n'est pas « trop petit » ; c'est l'**information exploitable
à cet horizon** qui manque probablement.

### 9.2 Les features sont-elles correctes ?
Elles sont **causales** (test de perturbation du futur Δ = 0 exact), reproductibles, documentées,
et non « mal calculées » (revue de code : 2 bugs mineurs corrigés — RSI ÷0, `is_last_bar_week` —,
impact faible).
**Mais** : (a) 96/100 features sont presque toutes des transformations **des prix** (momentum,
vol, range, microstructure de barre, calendrier, cross-section) → redondantes (forte
colinéarité) ; (b) le **z-score cross-section par date** retire le niveau et rend les features
comparables, mais aucune **sélection / screening univarié** n'a été faite ; (c) **aucune feature
exogène** (taux, news, sentiment, COT) ; (d) on n'a pas mesuré l'**IC** (corrélation
feature→label) — c'est le test manquant le plus important.

### 9.3 Les labels sont-ils « mal faits » ?
Ils sont **corrects par construction** (L1/L5 recalculés à la main, L3 vérifié cas par cas,
purge/embargo testés) et **cohérents avec le protocole**.
Mais leur **nature** pose problème : L1 = rendement normalisé par σ√h sur 1–24 barres → variance
dominée par le bruit ; **L3 est déséquilibré** (~75 % de classe 0 → prédire la majorité donne
déjà 74–90 % d'exactitude) ; le multi-tâches (L1+L3+L5) fait que **L5 (vol, très prévisible)
absorbe une grande partie du gradient** (la perte valid baisse grâce à L5, pas L1) ; le
sous-échantillonnage 1/h n'a pas été appliqué strictement partout (stride = h* dans les essais).
**Verdict partiel** : labels valides mais **très bruités et déséquilibrés** ; ils ne sont pas
la cause unique de l'échec mais amplifient la difficulté.

### 9.4 Calibration / implémentation
- Modèles **petits**, peu entraînés (A1 : 6 epochs max ; A2 : 10 ; A3 : 30 itérations), **pas de
  recherche d'hyperparamètres** (12 essais pré-enregistrés, budget fixé) — les pertes de
  validation **diminuent encore à la dernière epoch** (sous-entraînement probable).
- A3 : PPO non tuné, pas de reward shaping (pas de pénalité de variance), α ≈ 2 constant → turnover
  élevé.
- **Bugs** : revue de code faite (ruff/format 0 erreur, 131 tests) ; 2 bugs mineurs corrigés
  avant les runs ; rejeu identique ; régression testée.
- **Variabilité inter-seed énorme** (A1 4h : E11 −1,32 / E15 −0,07 / E16 +0,09) → les résultats
  sont dominés par le bruit : sans signal, ce qui reste est le coût de transaction.
**Verdict partiel** : l'implémentation est saine mais le budget/calibration est **faible**
(petit entraînement, peu de réglages) ; toutefois, le diagnostic fold 0 montre une corrélation
≈ 0 hors échantillon **dès le premier fold** — un sous-entraînement n'explique pas une absence
totale de compétence.

### 9.5 Synthèse et tests à faire pour trancher
Les preuves convergent : **aucune information directionnelle exploitable n'a été trouvée dans
ces features à ces horizons** ; le brut est ≈ 0 et les coûts produisent le négatif. Pour
discriminer proprement les 4 causes, il faudrait un **protocole de diagnostic** :
1. **Screening univarié** (IC de chaque feature vs L1/L3 par horizon, en walk-forward) — si tout
   est ≈ 0, la cause est « pas de signal dans les features » (causes 2/3), pas la calibration.
2. **Modèle linéaire simple** (ridge/logistique, régularisé) comme plancher : s'il ne fait rien,
   les réseaux ne feront rien de plus.
3. **Features exogènes** : taux/carry, COT, macro, news ; ou changer d'**horizon** (mensuel :
   carry, momentum documentés).
4. **Labels alternatifs** : L4 (rang cross-section), L2 (signe net de coût), horizon plus long.
5. **Calibration** : plus d'epochs, sweeps d'hyperparamètres **dans le train** (nested), seeds,
   et réglage du turnover (no-trade band, lissage).
6. **Coûts** : au vu du turnover (0,05–0,9), tester des politiques de trading à **turnover
   contraint** (seuils, lissage, rééquilibrage hebdomadaire) — PPO aurait dû l'apprendre mais
   son reward n'a pas suffi.

---

## 10. Ce qui est réutilisable, limites, pistes

- **Réutilisable tel quel** : `data/panels/fx_{1h,4h}.parquet` (25 instr., 2015→2026, DEV
  tronqué par `socle/config.py`), `features/fx_features.py` (96/100 features causales),
  `labels/fx_labels.py` (L1/L3/L5), `socle/` (engine, coûts, walk-forward purgé, DSR, registre
  SHA-256), `tools/run_baselines.py`, `reports/S0-baselines.*`, `docs/` (OBJECTIVE, ROADMAP,
  CONVENTIONS, FEATURES, LABELS, JUDGE), `tests/` (131 tests).
- **Non ouvert** : le hold-out 2022–2026 (toujours intact — c'est une ressource pour un futur
  candidat).
- **Limites** : données sans information exogène ; labels bruités ; pas de screening de signal ;
  budget d'entraînement faible ; pré-enregistrement limitant le nombre d'essais ; FX intraday
  réputé efficient.
- **Pistes** : voir §9.5 ; éventuellement nouveaux actifs (marchés actions/ETF) ou nouveaux
  horizons (mensuel) où la littérature montre des primes (carry, momentum, value).

---

## 11. Où trouver chaque chose (arborescence)

```
docs/OBJECTIVE.md      but, périmètre, critères (seuils), approches
docs/ROADMAP.md        M0→M8, portes G1→G8, séquencement
docs/CONVENTIONS.md    données, features, labels, backtest, repro
docs/FEATURES.md       catalogue des 96/100 features (formule, fenêtre)
docs/LABELS.md         L1/L3/L5, distributions, purge
docs/JUDGE.md          moteur, coûts, walk-forward, métriques, registre, S0
docs/STATUS.md         état d'avancement + journal
docs/CODE_REVIEW.md    revue de code (ruff, bugs corrigés)
docs/SYNTHESE-V2.md    ← ce document
socle/                 engine.py, costs.py, metrics.py, walkforward.py, registry.py, config.py
features/              fx_features.py
labels/                fx_labels.py
approaches/a1_mhtn/    README.md, REPORT.md, src/{dataset,model,train,evaluate}.py, configs.py, run.py, report.py
approaches/a2_cgat/    README.md, REPORT.md, src/{graph,dataset,model,train,evaluate}.py, configs.py, run.py, report.py
approaches/a3_ppo_pf/  README.md, REPORT.md, src/{data,env,model,ppo,evaluate}.py, configs.py, run.py, report.py
tools/                 build_panels.py, qa_panels.py, build_features.py, build_labels.py, run_baselines.py
reports/               DATA_QUALITY.*, FEATURES_BUILD.json, LABELS_STATS.json, S0-baselines.*,
                       A1/*.json + A1-MHTN.json, A2/*.json + A2-CGAT.json, A3/*.json + A3-PPO-PF.json
registry/trials.jsonl  registre des 35 essais (chaîne SHA-256)
tests/                 test_panels, test_features, test_labels, test_socle, test_a1_*, test_a2_*, test_a3_*
archive/v1_crypto/     ancien projet v1 (archivé)
.venv/                 Python 3.13 + torch 2.16.0+cpu (pour A1/A2/A3)
```

## 12. Repro & commandes

```
# tests
.venv/Scripts/python.exe -m pytest -p no:warnings                          # 131 passed
C:/Users/User/.../python-3.14.9... -m pytest -p no:warnings               # 108 passed, 4 skipped (sans torch)
ruff check .  ;  ruff format --check .

# régénérer les données (D:/SKULD requis)
"$PY" tools/build_panels.py ; "$PY" tools/qa_panels.py
"$PY" tools/build_features.py ; "$PY" tools/build_labels.py ; "$PY" tools/run_baselines.py

# évaluer un essai (pré-enregistre puis évalue)
.venv/Scripts/python.exe -m approaches.a1_mhtn.run --trial A1-E01
.venv/Scripts/python.exe -m approaches.a2_cgat.run --trial A2-E01
.venv/Scripts/python.exe -m approaches.a3_ppo_pf.run --trial A3-E01
.venv/Scripts/python.exe -m approaches.a1_mhtn.report   # → REPORT.md
```

## 13. Glossaire
- **L1 / L3 / L5** : cibles (rendement normalisé / triple-barrière / log-vol future).
- **DSR** : Deflated Sharpe Ratio (Bailey & López de Prado 2014) — corrige le Sharpe du nombre
  d'essais (n_trials).
- **Walk-forward purgé** : découpage train/valid/test chronologique avec suppression des lignes
  dont le label chevauche la phase suivante (purge = h+2 barres).
- **|w|₁ = 1** : somme des valeurs absolues des poids = 1 (gross exposure).
- **Turnover** : Σ|w_t − w_{t−1}| par barre.
- **Stress ×2** : coûts (spread + slippage) doublés.
- **Registre** : journal chaîné SHA-256 des essais pré-enregistrés (`registry/trials.jsonl`).
