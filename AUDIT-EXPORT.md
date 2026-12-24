# AUDIT-EXPORT — OROCHI v2 (FX intraday, IA) : dossier d'audit technique et quantitatif

Export généré le 2026-12-24. **Périmètre des chiffres : DEV uniquement (≤ 2021-12-31).**
Hold-out 2022-01-01 → 2026-12-18 **scellé** : aucun chargement, aucune lecture, aucun calcul.
`NON MESURÉ` = métrique jamais calculée — rien n'est estimé.

---

## 1. Identité, périmètre et contraintes

**Type de trading** : intraday → swing court (détention 1 h → 48 h), systématique, portefeuille
cross-section dollar-neutre (market-neutral), rebalancement périodique. Pas de scalping, pas de
HFT, pas de discrétion. Décision à la clôture de t ; exécution simulée close→close (A1/A2) ou
open_{t+1}→open_{t+1+stride} (A3).

**Marchés et instruments (25)** :
- 23 paires FX : EURUSD, USDJPY, GBPUSD, EURJPY, USDCHF, EURCHF, USDCAD, GBPJPY, AUDUSD, EURGBP,
  EURAUD, AUDJPY, EURCAD, NZDUSD, CHFJPY, CADJPY, USDSGD, GBPCHF, GBPAUD, GBPCAD, AUDCAD, AUDNZD,
  EURNZD
- 2 métaux : XAUUSD, XAGUSD
- Classes : devises (majeures/mineures/exotiques), métaux précieux. Pas d'indices, pas d'actions,
  pas de crypto.

**Timeframes** : 1h et 4h.

**Horizons de prédiction (= de détention)** :
- 1h : h ∈ {1, 4, 8, 24} barres → 1 h, 4 h, 8 h, 24 h
- 4h : h ∈ {1, 2, 6, 12} barres → 4 h, 8 h, 24 h, 48 h
- A1/A2 : le signal de trading utilise l'horizon h* = 24, 8 ou 4 barres (1h) / 12, 6 ou 2 (4h) ;
  rebalancement toutes les `stride` barres (= h* dans tous les essais A1/A2).
- A3 : détention = `stride` barres (24/8/4 en 1h ; 12/6/2 en 4h), exécution open_{t+1}.

**Période et découpage** :
| | 1h | 4h |
|---|---:|---:|
| total (2015-01-01 → 2026-12-18) | 1 856 977 lignes | 481 699 lignes |
| DEV ≤ 2021-12-31 | **1 086 507 lignes · 43 675 timestamps** | **281 750 lignes · 11 278 timestamps** |
| HOLDOUT 2022-01-01 → 2026-12-18 | 770 470 lignes | 199 949 lignes |
| statut hold-out | **jamais lu** | **jamais lu** |

Premier / dernier timestamp : 1h 2015-01-01 22:00 → 2026-12-18 21:00 UTC ; 4h 2015-01-01 20:00
→ 2026-12-18 20:00 UTC.

**Objectif chiffré et seuils de validation (pré-enregistrés, docs/OBJECTIVE.md)** — un essai
« survit » s'il satisfait **tous** :
| critère | seuil |
|---|---:|
| Sharpe net annualisé | ≥ 0,80 |
| t-statistique | ≥ 2,0 |
| DSR (n_trials cumulés) | ≥ 0,95 |
| maxDD | < 25 % |
| Sharpe stress ×2 | ≥ 0,80 |
| baselines battues | > meilleure baseline de son TF |
| variantes/seeds conformes | ≥ 3 |
| sous-périodes positives | ≥ 2/3 (folds) |
| turnover | ≤ 1,0 / jour |
| reproductibilité | rejeu identique |
| revue | concordante (0 bloquant) |
**G8 (hold-out)** : ouvert une seule fois pour un candidat unique ; CONFIRMÉ si Sharpe > 0 et
total > 0 ; FORT si Sharpe ≥ 0,8 ; ÉCHEC sinon. **Aucun candidat → jamais ouvert.**

**Contraintes matérielles** :
- CPU AMD Ryzen 7 4800H (8 cœurs / 16 threads), RAM 19,4 Go, Windows 11 ; **GPU GTX 1660 Ti 6 Go
  non utilisé** (tout en CPU, `torch.set_num_threads(8)`).
- `.venv` Python 3.13 : torch 2.16.0+cpu, numpy 2.5.5, pandas 3.1.2, pyarrow, scipy 1.18.1,
  scikit-learn 1.10.0. (Le python « Hermes » 3.14.9 sans torch sert au socle/labels/socle.)
- Temps observés (9 folds + chargement du panneau, par essai) : **A1 127–743 s** (11–80 s/fold ;
  chargement panneau 1h ≈ 24 s) ; **A2 15–112 s** (1–12 s/fold ; 4h ≈ 15–26 s/essai) ;
  **A3 93–743 s** (7–80 s/fold).

---

## 2. Données, exécution et coûts réels

**Source** : barres **Dukascopy** (bid et ask séparés, OHLCV tick), téléchargées par
`D:/SKULD/scripts/download_data.py` → `D:/SKULD/data/bars/<tf>/<CODE>/{bid,ask}.parquet`.
Vérification/assemblage : `tools/build_panels.py` ; QA : `tools/qa_panels.py` →
`reports/DATA_QUALITY.md|json`.

**Construction du prix** : jointure inner bid/ask sur le timestamp ; OHLC **mid = (bid+ask)/2** ;
`volume` = volume bid (ticks) ; `bid_close`, `ask_close` ; `spread = ask_close − bid_close` ;
`spread_bps = spread/close × 1e4`. Barres à `spread ≤ 0` supprimées (**1 barre en 1h**, 0 en 4h).
Panneau final : `ts, symbol, open, high, low, close, volume, bid_close, ask_close, spread,
spread_bps`. Aucun carnet, aucun trade, aucun volume en devise/nominal.

**Fuseaux et trous** : timestamps UTC ; week-ends absents (samedi/dimanche) ; pause quotidienne
des métaux (~21–22 h UTC en 1h) ; jours fériés. `max gap` 1h : 73 h (paires), 77 h (XAU/XAG) ;
4h : 72–76 h. Aucune interpolation, aucun remplissage. DST non modélisée (flags de session en UTC
fixe ; `is_last_bar_week` = vendredi ≥ 20 h UTC).

**Qualité (G1 PASS)** :
| | 1h | 4h |
|---|---:|---:|
| doublons | 0 | 0 |
| NaN OHLC | 0 | 0 |
| spread ≤ 0 (après nettoyage) | 0 | 0 |
| couverture DEV paires | 99,86–99,96 % | 99,96–100,00 % |
| couverture DEV XAU / XAG | 94,96 % / 94,69 % | 99,25 % / 99,25 % |
| zero-range (max par symbole) | 88 (XAUUSD, /41 355 = 0,21 %) | 1 |
| min couverture DEV | 94,69 % | 99,25 % |

**Hypothèses d'exécution simulée** :
- **A1/A2** (`socle/engine.py`) : `w_t` fixé à la clôture de la barre t (features ≤ t) →
  rendement `close_{t+1}/close_t − 1` (mid) ; poids constants entre dates d'échantillonnage
  (`ffill`) ; entrée/sortie au close ; **aucune latence, aucun ordre limite, aucun slippage
  aléatoire**.
- **A3** (`approaches/a3_ppo_pf/src/data.py`, `env.py`) : décision à la clôture t → exécution à
  l'**open de t+1** → sortie à l'**open de t+1+stride** ; rendement
  `RF = open[t+1+stride]/open[t+1] − 1` ; spread à la barre d'exécution (d+1).

**Modèle de coûts (complet)** :
`fees_t = Σ_i |w_{t,i} − w_{t−1,i}| · (½·spread_bps_{t,i} + 0,5 bp) / 1e4` (en rendement ;
`Δw_0 = w_0`).
- **Stress ×2** : `spread` ET `slippage` ×2 (`CostModel(mult=2.0)`).
- **Aucune** commission fixe, **aucun** funding/swap, **aucun** frais d'emprunt, **aucune**
  impact de marché, **aucune** latence modélisée. `slippage` = 0,5 bp forfaitaire par unité de
  turnover.
- Spreads (1h, bps) — **3 moins chers** : EURUSD 0,28 (p95 1,17) · USDJPY 0,35 (1,61) ·
  EURJPY 0,57 (2,67). **3 plus chers** : XAGUSD 13,60 (24,29) · AUDCAD 2,29 (6,80) ·
  EURNZD 2,05 (7,07). p95 les plus élevés : XAGUSD 24,29 · GBPCHF 7,72 · EURNZD 7,07.
- Spreads (4h, bps) — 3 moins chers : EURUSD 0,27 · USDJPY 0,33 · EURJPY 0,55 ; 3 plus chers :
  XAGUSD 13,52 (p95 22,82) · AUDCAD 2,24 (3,92) · EURNZD 1,98 (3,85).
- `spread_min` ≈ 1e-5 bps (arrondi flottant) ; 0 valeur ≤ 0.

---

## 3. Features et screening de signal

**Nombre** : **96 (1h)** / **100 (4h)** — `features/fx_features.py` → `docs/FEATURES.md` ;
`data/features/fx_{1h,4h}_features.parquet` (545,5 Mo / 164,4 Mo).

**Répartition par famille** :
| famille | 1h | 4h | exemples (1h) |
|---|---:|---:|---|
| momentum / tendance | 32 | 30 | `ret_k` (11 k), `mom_sharpe_{4,24,168}`, `ma_gap_W`, `ma_slope_W`, `boll_z_W`, `bb_pos_W`, `dd_W`, `rsi_14` |
| volatilité / range | 20 | 20 | `vol_W` (12..168), `vol_ratio`, `atr_norm`, `parkinson_W`, `gk_W`, `skew_W`, `kurt_W`, `tail_max_W`, `range_W`, `bar_range`, `gap`, `vol_of_vol`, `vol_z_1y` |
| microstructure | 9 | 9 | `spread_bps`, `spread_med_W`, `spread_z_W`, `ticks`, `tickvol_z`, `tickvol_rel`, `amihud`, `kyle`, `spread_vol_corr` |
| temps / session | 16 | 16 | `hod_sin/cos`, `dow_1..4`, `sess_asia/london/ny/overlap`, `hours_from_week_open`, `hours_to_week_close`, `is_last_bar_week`, `is_first_bar_week`, `is_rollover`, `month_end_flag` |
| cross-section / devises | 19 | 19 | `cs_rank_ret_k`, `cs_z_ret_k`, `cs_dispersion_k` (k=4,24,168), `usd_strength_k`, `base_strength_k`, `quote_strength_k`, `strength_diff_k` (k=24,168), `beta_cs`, `corr_xau` |
| multi-échelle 1h→4h | 0 | 6 | `h1_ret_max`, `h1_ret_min`, `h1_vol`, `h1_close_pos`, `h1_volume_share`, `h1_session` |
| **total** | **96** | **100** | |

**Types d'information couverts** : prix/OHLCV **oui** ; volume (ticks) **oui** ; microstructure
**oui mais proxy de barre** (spread, amihud, kyle sur barres — pas de carnet) ; temps/session
**oui** ; cross-section/devises **oui** ; **carnet/orderflow NON** ; **exogène (taux/carry, COT,
news, macro) NON**.

**Prétraitement / normalisation (exactement, appliquée dans les datasets A1/A2/A3 ; le parquet
reste brut)** : par date et par feature, **z-score cross-section** sur les 25 instruments
présents → **winsorisation ±3** → **NaN → 0** (warm-up, `strength*` pour XAU/XAG).
- Ce que ça **supprime** : le niveau absolu et la moyenne cross-sectionnelle par date (toute
  l'information de niveau/échelle) — ne conserve que le classement relatif et les écarts-types
  entre instruments.
- Ce que ça **conserve** : les rangs et amplitudes relatives entre les 25 instruments au même
  timestamp.

**Anti-leakage (tests)** : `tests/test_features.py::test_no_lookahead_future_shock` — sur un
panneau jouet, on multiplie prix ×1,7, volume ×5, spread ×2,5 **après** t → **Δ = 0 exact** sur
toutes les features ; `test_no_lookahead_future_rows_removed` — suppression des lignes futures →
features identiques. Fenêtres `rolling` s'arrêtant à t. Résultat : **causalité vérifiée**.

**Diagnostics de signal** : **IC univariés (Pearson/Spearman) feature→label : NON MESURÉ** ;
**colinéarité/VIF : NON MESURÉ** ; **importance de features : NON MESURÉ** ; stabilité
temporelle : NON MESURÉ.

---

## 4. Labels et cibles

**Formules exactes** (`labels/fx_labels.py`; par instrument sur sa propre séquence de barres) :
- **L1** `l1_h` : `r_{t,h} / (σ_t √h)` avec `r_{t,h} = close_{t+h}/close_t − 1`,
  `σ_t = std(ret_1)` sur 96 barres (1h) / 24 (4h) (ddof=1, min_periods=w).
- **L1cs** `l1cs_h` : `L1 − moyenne cross-section par date` (aucun modèle ne l'utilise).
- **L3** `l3_h` : triple-barrière : bornes `close_t·(1 ± 1,5·σ_t·√h)` → **+1** si la borne haute
  est touchée la 1re (high_{t+j} ≥ up), **−1** si la basse, **0** sinon (timeout) ou si la même
  barre touche les deux (ambigu, conservateur).
- **L5** `l5_h` : `log( sqrt( (1/h)·Σ_{j=1..h} ret1_{t+j}² ) )` (log-vol réalisée forward).
- Unités : L1 sans dimension (rendement normalisé par σ√h) ; L3 ∈ {−1,0,+1} ; L5 = log vol.

**Distribution réelle sur DEV** (recalculée sur les lignes `ts ≤ 2021-12-31` uniquement) :
| TF | h | n | L1 mean | L1 std | L1 skew | L1 kurt | L1 NaN | L3 +1 | L3 −1 | L3 0 | L3 NaN | L5 mean | L5 std | L5 NaN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1h | 1 | 1 086 507 | −0,0047 | 5,093 | −969,5 | 985 564 | 0,22 % | 11,49 % | 11,64 % | 76,64 % | 0,22 % | −7,747 | 1,371 | 0,27 % |
| 1h | 4 | 1 086 507 | −0,0086 | 4,853 | −485,1 | 248 179 | 0,22 % | 11,99 % | 12,36 % | 75,43 % | 0,22 % | −7,199 | 0,736 | 0,00 % |
| 1h | 8 | 1 086 507 | −0,0115 | 4,650 | −339,9 | 122 149 | 0,22 % | 12,44 % | 12,87 % | 74,47 % | 0,22 % | −7,076 | 0,634 | 0,00 % |
| 1h | 24 | 1 086 507 | −0,0199 | 4,714 | −204,6 | 45 198 | 0,22 % | 13,41 % | 13,74 % | 72,63 % | 0,22 % | −6,940 | 0,512 | 0,00 % |
| 4h | 1 | 281 750 | −0,0114 | 6,290 | −503,5 | 262 384 | 0,21 % | 13,06 % | 13,51 % | 73,22 % | 0,21 % | −7,060 | 1,335 | 0,13 % |
| 4h | 2 | 281 750 | −0,0146 | 5,857 | −356,2 | 132 605 | 0,21 % | 13,81 % | 14,30 % | 71,68 % | 0,21 % | −6,678 | 0,892 | 0,00 % |
| 4h | 6 | 281 750 | −0,0284 | 6,578 | −210,5 | 46 205 | 0,21 % | 15,25 % | 15,65 % | 68,89 % | 0,21 % | −6,375 | 0,606 | 0,00 % |
| 4h | 12 | 281 750 | −0,0394 | 6,548 | −151,0 | 24 014 | 0,21 % | 15,77 % | 16,14 % | 67,88 % | 0,21 % | −6,296 | 0,535 | 0,00 % |
- Queues : L1 a des valeurs extrêmes (min −5177,9 ; max 106,1 pour 1h h=1 ; skew −969, kurt
  985 564) car σ_t peut être très petite ; **1,70 % des |l1_1| > 3** ; après winsorisation ±3 :
  std = 0,955. L3 h=1 : classe 0 = 76,6 % (toute prédiction « majorité » = 0,77 d'exactitude).

**Purge / embargo / chevauchement** :
- `purge_last_train_pos(p, h) = p − h − 2` (les derniers `h+2` indices du train avant le début
  de la phase suivante sont éliminés) ; `purge_train_mask` dans `labels/fx_labels.py`.
- `walk_forward` : purge = `h = max(horizons)` = 24 (1h) / 12 (4h).
- **Sous-échantillonnage** : dans A1/A2 `stride = h*` (donc 1 label toutes les h* barres quand
  h* = h ; sinon les labels se chevauchent — **chevauchement non strictement supprimé**) ;
  A3 : stride = 24/8/4 (1h) ou 12/6/2 (4h), labels non utilisés (RL).
- **Alignement cible / tradé** : cible entraînée = **L1 absolu** (non dé-moyenné), le portefeuille
  = `demean(pred L1)` → normalisé |w|₁=1 : linéaire, donc cohérent (équivalent à prédire L1cs) ;
  L3 et L5 sont des tâches auxiliaires (jamais utilisées pour trader) ; A3 n'a pas de cible
  supervisée (récompense = rendement net open→open).

---

## 5. Baselines

**Baselines exécutées (S0, `tools/run_baselines.py` → `reports/S0-baselines.md|json`)** —
rééquilibrage quotidien (dernière barre du jour), dollar-neutres, mêmes coûts, DEV, pas de
vol-target :

| TF | baseline | Sharpe net | Sharpe brut (gross) | Sharpe ×2 | t | maxDD | total | turnover/bar | frais (bps/bar) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1h | tsmom_5j | −1,58 | −0,31 | −2,83 | −4,19 | −0,396 | −37,6 % | 0,036 | 0,086 |
| 1h | tsmom_20j | −1,33 | −0,36 | −2,29 | −3,51 | −0,324 | −31,5 % | 0,026 | 0,063 |
| 1h | random_weights | −4,15 | −0,23 | −7,43 | −10,98 | −0,553 | −55,2 % | 0,076 | 0,173 |
| 1h | equal_weight_long | −0,85 | −0,04 | −1,66 | −2,26 | −0,221 | −18,9 % | 0,016 | 0,045 |
| 4h | tsmom_5j | −1,18 | −0,29 | −2,05 | −3,16 | −0,325 | −30,2 % | 0,107 | 0,236 |
| 4h | tsmom_20j | −0,90 | −0,35 | −1,45 | −2,42 | −0,241 | −23,0 % | 0,060 | 0,139 |
| 4h | random_weights | −3,94 | −0,29 | −6,97 | −10,59 | −0,540 | −53,9 % | 0,274 | 0,637 |
| 4h | equal_weight_long | 0,07 | 0,09 | 0,05 | 0,18 | −0,069 | +1,2 % | 0,001 | 0,004 |

- `gross` = Sharpe avant coûts (rendement brut) ; `net` = après `fees`.
- **Baselines ML tabulaires simples (Ridge / Logistique / LightGBM / XGBoost) : AUCUNE exécutée
  → NON MESURÉ.**
- **win rate / profit factor : NON MESURÉ** (pour toutes les baselines aussi).
- Baselines supplémentaires : QLIKE/MSE de prévision L5 : NON MESURÉ.

---

## 6. Détail complet de chaque modèle IA / ML / DL / RL

### 6.1 A1 — MHTN (Multi-Horizon Temporal Network) — statut : **testée → NO-GO**
- **Hypothèse** : un TCN causal sur les T dernières barres des features normalisées (25
  instruments) peut prédire simultanément 4 horizons × 3 cibles (L1 régression, L3 3 classes,
  L5 log-vol) ; le signal = L1(h*).
- **Architecture** (`approaches/a1_mhtn/src/model.py`) :
  - entrée `x : (B, T, F)` ; F = 96 (1h) / 100 (4h) ; T = 24 (1h base), 48 (E04) ; 12 (4h base),
    24 (E14).
  - 3 blocs résiduels TCN : `Conv1d(C_in → C_out=16, k=3, dilation=d)`, padding causal à gauche,
    BatchNorm1d, ReLU, dropout 0.1, skip `Conv1d 1×1` si C_in≠C_out ; dilations (1,2,4).
  - sortie = représentation à la dernière barre `h ∈ R^16` → 12 têtes linéaires (ModuleDict) :
    L1 (1), L3 (3 logits), L5 (1) par horizon.
  - **Paramètres : 8 180 (F=96, C=16) / 8 436 (F=100, C=16)**. ⚠️ le README A1 indique 19 412
    — ce chiffre correspond à C=32 (mesure de benchmark), pas à la config utilisée (C=16).
- **Loss** : moyenne sur H=4 horizons de `1,0·MSE(L1) + 1,0·CE(L3) + 1,0·MSE(L5)` ; masquage
  par `NaN` (masques par élément : `torch.isfinite` / target ≥ 0 pour la CE) ; L1 winsorisé ±3 ;
  L5 standardisé (moyenne/écart du train du fold, par horizon) puis ±3 ; classes L3 {−1→0, 0→1,
  +1→2} (NaN → −1 masqué).
- **Entraînement** : AdamW lr 1e-3, weight_decay 1e-4, batch 256, max_epochs 6, patience 2
  (early stopping sur la perte de validation), dropout 0.1, seed 0 (seed 1/2 en E05/E06),
  pas de scheduler, pas d'ensembling.
- **Dynamique fold 0 (A1-E01, 1h)** — 6 epochs :
  train = [3,6905 → 2,7173 → 2,6274 → 2,5857 → 2,5600 → 2,5372] ;
  valid = [2,4386 → 2,2571 → 2,2127 → 2,1786 → 2,1859 → 2,1717].
  **Composante de loss qui baisse : NON MESURÉ** (seule la perte totale est enregistrée) ; la
  corrélation L1 hors échantillon ≈ 0 ⇒ la baisse ne vient pas de L1 (L5/L3 probables, non
  décomposé).
- **Diagnostics hors échantillon (fold 0, test)** : corr(pred L1, L1) = −0,0248 / +0,0107 /
  +0,0253 / −0,0364 (h=1/4/8/24) ; R² = −0,0365 / −0,0477 / −0,0129 / −0,0372 ; exactitude L3 =
  0,898 / 0,836 / 0,871 / 0,740 = **exactement la classe majoritaire** (0,898 / 0,836 / 0,871 /
  0,740) ; calibration, entropie, distribution des prédictions : **NON MESURÉ**.
- **Essais** : 12 pré-enregistrés, 11 exécutés (**A1-E03 non lancé**).

### 6.2 A2 — CGAT (Currency Graph Attention Network) — statut : **testée → NO-GO**
- **Hypothèse** : les 25 instruments partagent 11 devises (9 FX + XAU + XAG) ; un GAT biparti
  instruments ↔ devises fait circuler l'information via les devises communes.
- **Graphe** (`src/graph.py`) : 25 nœuds instruments + 11 devises = **36 nœuds** ; arêtes
  instrument ↔ base / quote + self-loops ; **aucune** arête instrument–instrument ni devise–devise.
- **Architecture** (`src/model.py`) : `inst_proj = Linear(F→32)` ; `curr_emb = Parameter(11×32)` ;
  2 couches GAT denses (2 têtes, `W: Linear(d→heads·d)`, `a: (heads, 2d)`, LeakyReLU 0.2,
  softmax sur sources masquées par adj, dropout 0.1, `proj Linear(heads·d→d)`, LayerNorm
  résiduel) ; têtes : `head_l1 Linear(32→H)`, `head_l3 Linear(32→3H)`, `head_l5 Linear(32→H)`.
  **Paramètres : 12 756 (d=32, 2 têtes, 2 couches, F=96)** ; variante d=64, 4 têtes (E04/E14) :
  **75 156**.
- **Loss / entraînement** : identiques à A1 (même perte masquée, AdamW, lr 1e-3, wd 1e-4) ;
  batch 64 dates (=1600 lignes), max_epochs 10, patience 3 ; seed 0/1/2 ; pas d'ensembling.
- **Dynamique fold 0 (A2-E01, 1h)** — 10 epochs :
  train = [3,445 → 2,926 → 2,709 → 2,594 → 2,545 → 2,529 → 2,507 → 2,495 → 2,485 → 2,478] ;
  valid = [2,828 → 2,632 → 2,409 → 2,225 → 2,182 → 2,205 → 2,140 → 2,130 → 2,119 → 2,117].
  Décomposition par composante : **NON MESURÉ**.
- **Diagnostics hors échantillon (fold 0)** : corr = +0,0100 / +0,0031 / −0,0013 / −0,0067 ;
  R² = −0,0104 / −0,0078 / −0,0076 / −0,0157 ; exactitude L3 = 0,781 / 0,767 / 0,753 / 0,726 =
  **classe majoritaire** ; calibration/entropie : **NON MESURÉ**.
- **Essais** : 12 pré-enregistrés, 12 exécutés.

### 6.3 A3 — PPO-PF (PPO portefeuille) — statut : **testée → NO-GO**
- **Hypothèse** : l'agent choisit directement le portefeuille dollar-neutre |w|₁=1, récompensé
  par le rendement net (coûts inclus), en exécution open_{t+1} ; le RL optimise directement
  l'objectif net (contrairement aux proxys supervisés L1).
- **Architecture** (`src/model.py`) : `ActorCritic` : encodeur partagé par instrument
  `Linear(F→32)+Tanh` ; score `s_i = tête(h_i) + α·w_prev_i` (α scalaire apprise, init 2,0) ;
  action `z ~ N(s, σ²)` (σ scalaire apprise, log_std init −1,0) ; poids = `tanh(z)` → centrage
  → |w|₁=1 → masque ; critique = pooling (moyenne, écart-type) des embeddings des présents →
  MLP 2H→H→1. **Paramètres : 5 252 (F=96, h=32) / 5 380 (F=100) ; h=64 → 14 596.**
  ⚠️ le README A3 indique « ~4 000 » : chiffre approximatif erroné.
- **Loss (PPO)** : `L = −E[min(r·Â, clip(r,1−0.2,1+0.2)·Â)] + 0.5·MSE(V, R) − 0.0·entropie`
  (ent_coef 0) ; GAE γ=0,99 λ=0,95 ; `r = exp(logp − logp_old)` ; logp gaussien sommé sur les
  instruments présents.
- **Entraînement** : Adam lr 1e-3 ; 30 itérations ; chaque itération = rollout complet du fold
  (épisode unique) + 4 epochs PPO ; batch = épisode entier (pas de minibatch) ; pas d'early
  stopping ; reward_scale 100 ; grad clip 0,5 ; `log_std ∈ [−3, 0.5]` ; seed 0/1/2 ; pas
  d'ensembling ; 1 seul essai par config (sauf seeds).
- **Dynamique fold 0 (A3-E01, 1h)** (30 itérations) :
  it 0 : mean_r_net −0,00013 · mean_turn 1,056 · p_loss −0,0466 · v_loss 0,852 · kl 0,0196 ·
  σ 0,368 · α 1,996 ;
  it 15 : −0,00011 · 1,062 · −0,0183 · 0,418 · 0,0131 · 0,362 · 1,968 ;
  it 29 : −0,00004 · 1,094 · −0,0119 · 0,468 · 0,0207 · 0,358 · 1,964.
  (mean_turn = turnover du rollout stochastique d'entraînement ; évaluation déterministe :
  turnover 0,583/step.)
- **Diagnostics hors échantillon** : corrélation/R² : **NON MESURÉ** (pas de cible supervisée) ;
  win rate / profit factor : **NON MESURÉ**.
- **Essais** : 12 pré-enregistrés, 12 exécutés.

---

## 7. Transformation prédiction → portefeuille → exécution

- **A1/A2** (`weights_from_scores` dans `a1_mhtn/src/dataset.py` / `weights_from_dense` dans
  `a2_cgat/src/dataset.py`) : à chaque date d'échantillonnage, score = prédiction L1(h*) par
  instrument ; **dé-moyennage cross-section**, division par Σ|·| → **|w|₁ = 1** ; poids 0 si
  dénominateur nul ; `ffill` sur toutes les barres entre deux dates ; **levier = 1, pas de
  vol-targeting, pas de seuil d'entrée/sortie, pas de SL/TP, pas de plafond par actif, pas de
  no-trade band, pas de filtre de régime**.
- **A3** : `w = tanh(z)`, masque de présence, centrage, |w|₁=1 ; persistance α·w_prev (apprise) ;
  pas de vol-targeting, pas de seuils, pas de plafond.
- **Contrôles du turnover / risque** : **aucun** (hors coûts dans la récompense pour A3 et
  `stride`). Pas d'EMA, pas de no-trade band, pas de filtre de régime.
- **Chiffres réels** (par essai, voir §8 pour le tableau complet):
  - A1/E01 (1h, stride 24) : turnover **0,055/barre → 1,32/jour** (×24) ; frais 0,108 bps/bar
    (E04/E05) ; vol annualisée 4,5 % ; **|w|₁ = 1 (brut), Σw = 0 (net)**.
  - A2/E11 (4h, stride 12) : turnover 0,098/barre → **0,59/jour** ; frais 0,154 bps/bar ; vol
    3,8 %.
  - A3/E01 (1h, stride 24) : turnover 0,583/step (≈ 0,58/jour) ; frais 1,08 bps/step ; vol 3,9 %.
  - **Concentration par actif (HHI / parts) : NON MESURÉ.**
  - **Exposition brute/nette** : brute = 1,0 par construction (|w|₁=1), nette = 0 (dé-moyenné).

---

## 8. Protocole de validation et tableau exhaustif des résultats

**Validation** (`socle/walkforward.py` : `purged_folds(dates, h)`), identique pour A1/A2/A3 :
- **walk-forward chronologique purgé** ; fold k : **train 2 ans → valid 3 mois → test 6 mois** ;
  ancre +6 mois (les fenêtres test sont contiguës, pas de chevauchement) ; **9 folds** sur DEV.
- fold 0 : train 2015-01-01 → 2016-12-29 (puis valid 2017-01-01 → 2017-03-30, test 2017-04-02 →
  2017-10-01) ; fold 8 : test 2021-04-01 → 2021-10-01. Tailles 1h (fold 0) : 12 481 / 1 535 /
  3 121 barres ; 4h : 3 208 / 390 / 806 barres.
- purge : dernière ligne train ≤ pos(valid_start) − h − 2 (idem valid → test), h = 24 (1h) /
  12 (4h). Aucune fuite de label.
- Évaluation : concat des rendements nets des fenêtres test → Sharpe (√6240 en 1h, √1560 en 4h
  pour A1/A2 ; pour A3 `ppy = bars_an/stride` = 260/130), t-stat, DSR, maxDD, total, turnover,
  vol, gross, frais ; stress ×2 recalculé sur les mêmes poids avec coûts doublés.
- **A3 seule** : décision/exécution open→open ; proto sinon identique.

**Registre / multiple testing** :
- `registry/trials.jsonl` — chaîne SHA-256 (`hash = sha256(prev_hash + "|" + json_canonique)`,
  `prev_hash = "GENESIS"` pour le premier) ; `preregister()` avant évaluation, `verify_chain()`
  et `count_trials()` (n_trials) → utilisés par le DSR. **35 entrées** : A1 11 (E01, E02, E04,
  E05, E06, E11–E16), A2 12, A3 12 ; **n_trials = rang de l'essai (1 → 35)**.
- **Essais exploratoires non enregistrés** : tests de fumée (`--smoke`), 2 diagnostics fold 0
  (A1-E01, A2-E01) — non comptés dans le registre. **Nombre exact : NON MESURÉ** (non journalisé).
  v1 archivé : 162 essais (hors périmètre).
- **DSR** (`socle/metrics.py`, Bailey & López de Prado 2014) :
  `SR0 = √(1/(T−1))·[(1−γ)Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))]`, γ = 0,5772, N = n_trials ;
  `DSR = Φ( (SR − SR0)·√(T−1) / √(1 − γ3·SR + (γ4−1)/4·SR²) )` avec SR périodique, γ3 skew,
  γ4 kurtosis non-excess. **PBO : NON MESURÉ (non implémenté).**

**Tableau exhaustif des 35 essais** (DEV, 9 folds) — net = après coûts ; gross = avant coûts
(NON MESURÉ si non enregistré à l'époque de l'essai) ; ×2 = stress coûts ×2 ; turnover = par
barre pour A1/A2, par pas de décision pour A3 ; turnover/jour = ramené au jour :
| A1-E01 | A1-MHTN | 1h | T=24, stride=24, h*=24, seed=0 | -0.78 | NON MESURÉ | -2.22 | -1.66 | 0.048 | -0.184 | -15.2 % | 0.055 | 1.32 | 0.045 |
| A1-E02 | A1-MHTN | 1h | T=24, stride=8, h*=8, seed=0 | -3.80 | NON MESURÉ | -7.54 | -8.06 | 0.000 | -0.466 | -46.5 % | 0.136 | 3.26 | 0.036 |
| A1-E04 | A1-MHTN | 1h | T=48, stride=24, h*=24, seed=0 | -1.03 | 0.49 | -2.51 | -2.18 | 0.000 | -0.198 | -18.8 % | 0.055 | 1.33 | 0.044 |
| A1-E05 | A1-MHTN | 1h | T=24, stride=24, h*=24, seed=1 | -1.60 | -0.05 | -3.11 | -3.40 | 0.000 | -0.297 | -27.2 % | 0.056 | 1.35 | 0.044 |
| A1-E06 | A1-MHTN | 1h | T=24, stride=24, h*=24, seed=2 | -1.38 | 0.33 | -3.05 | -2.92 | 0.000 | -0.241 | -21.9 % | 0.058 | 1.39 | 0.039 |
| A1-E11 | A1-MHTN | 4h | T=12, stride=12, h*=12, seed=0 | -1.32 | -0.55 | -2.08 | -2.86 | 0.000 | -0.213 | -20.8 % | 0.107 | 0.64 | 0.037 |
| A1-E12 | A1-MHTN | 4h | T=12, stride=6, h*=6, seed=0 | -1.31 | NON MESURÉ | -2.76 | -2.83 | 0.000 | -0.215 | -20.2 % | 0.207 | 1.24 | 0.037 |
| A1-E13 | A1-MHTN | 4h | T=12, stride=2, h*=2, seed=0 | -2.41 | NON MESURÉ | -5.54 | -5.20 | 0.000 | -0.376 | -37.0 % | 0.500 | 3.00 | 0.041 |
| A1-E14 | A1-MHTN | 4h | T=24, stride=12, h*=12, seed=0 | -1.30 | NON MESURÉ | -2.08 | -2.80 | 0.000 | -0.211 | -19.6 % | 0.108 | 0.65 | 0.036 |
| A1-E15 | A1-MHTN | 4h | T=12, stride=12, h*=12, seed=1 | -0.07 | NON MESURÉ | -0.81 | -0.14 | 0.074 | -0.074 | -1.7 % | 0.107 | 0.64 | 0.041 |
| A1-E16 | A1-MHTN | 4h | T=12, stride=12, h*=12, seed=2 | 0.09 | NON MESURÉ | -0.63 | 0.19 | 0.116 | -0.101 | 1.3 % | 0.105 | 0.63 | 0.038 |
| A2-E01 | A2-CGAT | 1h | stride=24, h*=24, d=32, heads=2, seed=0 | -1.53 | -0.10 | -2.92 | -3.24 | 0.000 | -0.234 | -22.6 % | 0.050 | 1.20 | 0.037 |
| A2-E02 | A2-CGAT | 1h | stride=8, h*=8, d=32, heads=2, seed=0 | -2.98 | 0.19 | -6.01 | -6.31 | 0.000 | -0.398 | -39.8 % | 0.116 | 2.79 | 0.038 |
| A2-E03 | A2-CGAT | 1h | stride=4, h*=4, d=32, heads=2, seed=0 | -4.64 | 1.40 | -10.35 | -9.83 | 0.000 | -0.582 | -57.6 % | 0.249 | 5.99 | 0.041 |
| A2-E04 | A2-CGAT | 1h | stride=24, h*=24, d=64, heads=4, seed=0 | -1.53 | -0.22 | -2.81 | -3.23 | 0.000 | -0.260 | -24.3 % | 0.049 | 1.17 | 0.040 |
| A2-E05 | A2-CGAT | 1h | stride=24, h*=24, d=32, heads=2, seed=1 | -1.58 | -0.20 | -2.92 | -3.34 | 0.000 | -0.254 | -24.7 % | 0.050 | 1.20 | 0.040 |
| A2-E06 | A2-CGAT | 1h | stride=24, h*=24, d=32, heads=2, seed=2 | -1.26 | 0.09 | -2.59 | -2.67 | 0.000 | -0.211 | -20.2 % | 0.049 | 1.17 | 0.039 |
| A2-E11 | A2-CGAT | 4h | stride=12, h*=12, d=32, heads=2, seed=0 | 0.36 | 0.99 | -0.27 | 0.77 | 0.139 | -0.060 | 6.2 % | 0.098 | 0.59 | 0.038 |
| A2-E12 | A2-CGAT | 4h | stride=6, h*=6, d=32, heads=2, seed=0 | -1.09 | 0.25 | -2.39 | -2.34 | 0.000 | -0.193 | -16.6 % | 0.194 | 1.16 | 0.035 |
| A2-E13 | A2-CGAT | 4h | stride=2, h*=2, d=32, heads=2, seed=0 | -3.54 | -0.04 | -6.89 | -7.63 | 0.000 | -0.466 | -46.3 % | 0.508 | 3.05 | 0.038 |
| A2-E14 | A2-CGAT | 4h | stride=12, h*=12, d=64, heads=4, seed=0 | -0.40 | 0.25 | -1.05 | -0.86 | 0.003 | -0.131 | -7.3 % | 0.100 | 0.60 | 0.039 |
| A2-E15 | A2-CGAT | 4h | stride=12, h*=12, d=32, heads=2, seed=1 | -0.43 | 0.27 | -1.13 | -0.93 | 0.002 | -0.107 | -7.2 % | 0.099 | 0.59 | 0.036 |
| A2-E16 | A2-CGAT | 4h | stride=12, h*=12, d=32, heads=2, seed=2 | -0.68 | 0.02 | -1.36 | -1.46 | 0.000 | -0.135 | -10.1 % | 0.093 | 0.56 | 0.033 |
| A3-E01 | A3-PPO-PF | 1h | stride=24, hidden=32, seed=0, iter=30 | -1.79 | -1.06 | -2.52 | -3.80 | 0.000 | -0.277 | -27.0 % | 0.583 | 0.58 | 0.039 |
| A3-E02 | A3-PPO-PF | 1h | stride=8, hidden=32, seed=0, iter=30 | -2.51 | -0.67 | -4.33 | -5.32 | 0.000 | -0.376 | -36.8 % | 0.485 | 1.46 | 0.040 |
| A3-E03 | A3-PPO-PF | 1h | stride=4, hidden=32, seed=0, iter=30 | -3.48 | -0.70 | -6.24 | -7.38 | 0.000 | -0.466 | -46.4 % | 0.401 | 2.41 | 0.040 |
| A3-E04 | A3-PPO-PF | 1h | stride=24, hidden=64, seed=0, iter=30 | -1.27 | -0.23 | -2.30 | -2.69 | 0.000 | -0.206 | -19.7 % | 0.884 | 0.88 | 0.038 |
| A3-E05 | A3-PPO-PF | 1h | stride=24, hidden=32, seed=1, iter=30 | -0.34 | 0.44 | -1.12 | -0.72 | 0.003 | -0.094 | -6.7 % | 0.706 | 0.71 | 0.043 |
| A3-E06 | A3-PPO-PF | 1h | stride=24, hidden=32, seed=2, iter=30 | -0.79 | -0.04 | -1.53 | -1.67 | 0.001 | -0.189 | -14.2 % | 0.671 | 0.67 | 0.042 |
| A3-E11 | A3-PPO-PF | 4h | stride=12, hidden=32, seed=0, iter=30 | -1.06 | -0.67 | -1.44 | -2.28 | 0.000 | -0.188 | -17.7 % | 0.740 | 0.37 | 0.039 |
| A3-E12 | A3-PPO-PF | 4h | stride=6, hidden=32, seed=0, iter=30 | -1.07 | -0.38 | -1.76 | -2.32 | 0.000 | -0.191 | -17.6 % | 0.635 | 0.63 | 0.038 |
| A3-E13 | A3-PPO-PF | 4h | stride=2, hidden=32, seed=0, iter=30 | -1.90 | -0.30 | -3.50 | -4.10 | 0.000 | -0.281 | -27.9 % | 0.474 | 1.42 | 0.037 |
| A3-E14 | A3-PPO-PF | 4h | stride=12, hidden=64, seed=0, iter=30 | -0.36 | 0.09 | -0.81 | -0.78 | 0.002 | -0.085 | -6.4 % | 0.827 | 0.41 | 0.037 |
| A3-E15 | A3-PPO-PF | 4h | stride=12, hidden=32, seed=1, iter=30 | -0.02 | 0.43 | -0.46 | -0.04 | 0.015 | -0.108 | -0.7 % | 0.847 | 0.42 | 0.040 |
| A3-E16 | A3-PPO-PF | 4h | stride=12, hidden=32, seed=2, iter=30 | -0.75 | -0.36 | -1.14 | -1.62 | 0.000 | -0.145 | -13.0 % | 0.743 | 0.37 | 0.039 |

**Sharpe net par fold (9 fenêtres test de 6 mois) et nombre de folds positifs** :
| essai | f0 | f1 | f2 | f3 | f4 | f5 | f6 | f7 | f8 | positifs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-E01 | -4.26 | -3.38 | -2.06 | -1.98 | -0.33 | -0.2 | 1.5 | -1.45 | -0.63 | 1/9 |
| A1-E02 | -5.94 | -4.23 | -6.95 | -4.4 | -2.46 | -3.06 | -2.04 | -3.44 | -4.09 | 0/9 |
| A1-E04 | -3.19 | -2.93 | -3.32 | -1.53 | -1.7 | -0.9 | 1.64 | -1.88 | -1.04 | 1/9 |
| A1-E05 | -2.87 | -2.87 | -0.84 | -2.67 | -0.49 | -1.63 | -2.96 | -0.67 | 0.4 | 1/9 |
| A1-E06 | -3.55 | -2.35 | -1.2 | -3.4 | -0.86 | -1.06 | -2.13 | 1.26 | -0.75 | 1/9 |
| A1-E11 | -2.22 | 0.34 | -0.88 | 0.27 | -1.39 | -2.92 | -2.11 | -0.67 | -1.11 | 2/9 |
| A1-E12 | -1.45 | -1.51 | -2.18 | -3.89 | -2.58 | 1.2 | 0.03 | -3.17 | -0.68 | 2/9 |
| A1-E13 | -1.62 | -2.8 | -3.93 | -2.65 | -3.15 | -2.88 | 0.01 | -3.25 | -3.58 | 1/9 |
| A1-E14 | -0.64 | -0.57 | -0.33 | -0.76 | -3.14 | -2.78 | -0.37 | -2.49 | -0.09 | 0/9 |
| A1-E15 | -0.31 | -1.01 | -0.35 | 0.72 | 0.36 | -1.24 | 1.83 | -1.24 | 0.19 | 4/9 |
| A1-E16 | 0.45 | 0.31 | -1.27 | 0.37 | -1.4 | -0.8 | 3.31 | -1.55 | 0.17 | 5/9 |
| A2-E01 | -4.19 | -4.81 | -0.6 | -3.13 | -0.46 | -0.86 | -0.53 | -1.34 | 0.21 | 1/9 |
| A2-E02 | -3.23 | -4.47 | -3.12 | -3.74 | -2.86 | -4.3 | -1.5 | -2.81 | -1.36 | 0/9 |
| A2-E03 | -3.91 | -7.49 | -7.6 | -4.4 | -7.88 | -5.1 | -2.45 | -2.85 | -4.92 | 0/9 |
| A2-E04 | -2.9 | -4.27 | -3.96 | -2.25 | -0.09 | -1.85 | -0.2 | -1.15 | 0.83 | 1/9 |
| A2-E05 | -3.83 | -3.85 | -1.76 | 0.12 | 2.8 | -3.27 | -0.66 | -3.16 | -0.32 | 2/9 |
| A2-E06 | -1.7 | -3.07 | -3.4 | -2.23 | 0.72 | -2.16 | 1.38 | -0.84 | -1.2 | 2/9 |
| A2-E11 | -0.25 | 1.42 | -0.79 | 0.6 | -0.03 | 0.53 | 2.13 | -2.5 | 1.23 | 5/9 |
| A2-E12 | 0.95 | -2.33 | -3.93 | -2.6 | -2.16 | -0.09 | -1.29 | -0.27 | 0.15 | 2/9 |
| A2-E13 | -4.13 | -1.93 | -5.72 | -4.5 | -4.88 | -3.45 | -3.27 | -3.7 | -2.17 | 0/9 |
| A2-E14 | -0.78 | -1.18 | -0.44 | 0.84 | -2.48 | -0.2 | 0.77 | -1.6 | 1.34 | 3/9 |
| A2-E15 | -0.1 | 0.05 | -1.18 | -1.33 | -0.72 | -1.42 | 1.4 | -1.27 | 0.23 | 3/9 |
| A2-E16 | -1.9 | 1.43 | -1.59 | -0.9 | -2.78 | 0.42 | -0.81 | -1.14 | 0.39 | 3/9 |
| A3-E01 | -2.71 | -1.58 | -0.12 | -3.05 | -1.77 | 0.14 | -3.37 | -2.4 | -1.58 | 1/9 |
| A3-E02 | -0.56 | -3.07 | -5.74 | -3.04 | -2.23 | -1.24 | -4.42 | -1.81 | -2.36 | 0/9 |
| A3-E03 | -1.79 | -6.32 | -4.66 | -3.6 | -4.18 | -1.09 | -4.57 | -4.4 | -3.32 | 0/9 |
| A3-E04 | -4.74 | -1.0 | -2.36 | -3.64 | -1.35 | 1.66 | 0.69 | -0.82 | -2.9 | 2/9 |
| A3-E05 | -0.89 | -1.41 | -1.2 | 1.27 | 0.7 | -0.49 | 0.23 | -0.53 | -0.97 | 3/9 |
| A3-E06 | -3.67 | -0.24 | -3.06 | -2.92 | -2.12 | -0.13 | 1.49 | 1.12 | -0.77 | 2/9 |
| A3-E11 | -1.29 | -1.95 | 0.81 | -1.59 | 0.74 | 0.03 | -3.26 | -1.01 | -1.03 | 3/9 |
| A3-E12 | -1.08 | -1.89 | 0.87 | -1.66 | -1.47 | -1.12 | -0.94 | -0.89 | -1.62 | 1/9 |
| A3-E13 | -3.71 | -2.85 | -0.63 | -2.14 | 0.04 | -0.49 | -1.49 | -2.34 | -4.19 | 1/9 |
| A3-E14 | -1.77 | 0.11 | -1.6 | -0.63 | 0.93 | 1.9 | 0.0 | -1.26 | -1.49 | 3/9 |
| A3-E15 | 0.47 | -1.47 | 1.72 | -0.34 | -1.28 | -1.34 | -0.28 | 2.03 | 1.09 | 4/9 |
| A3-E16 | -2.81 | 2.0 | -1.73 | -0.35 | -1.08 | -1.1 | -1.73 | 0.34 | 0.09 | 3/9 |

**Stabilité** :
- **Dispersion inter-seeds** (même config, seeds 0/1/2) :
  - A1 1h stride24 : −0,78 / −1,60 / −1,38 (E01/E05/E06) ; A1 4h stride12 : −1,32 / −0,07 / +0,09 ;
  - A2 1h stride24 : −1,53 / −1,58 / −1,26 ; A2 4h stride12 : +0,36 / −0,43 / −0,68 ;
  - A3 1h stride24 : −1,79 / −0,34 / −0,79 ; A3 4h stride12 : −1,06 / −0,02 / −0,75.
- **Par année / sous-période** : par fold (6 mois) ci-dessus ; **par année calendaire : NON
  MESURÉ**.
- **Par actif (meilleurs/pires contributeurs brut et net) : NON MESURÉ.**
- **Par régime de volatilité : NON MESURÉ.**

---

## 9. État du code, bugs et limites connues

**Code** : `socle/` (engine, costs, metrics, walkforward, registry, config), `features/`,
`labels/`, `approaches/a1_mhtn|a2_cgat|a3_ppo_pf` (src + configs + run + report), `tools/`,
`tests/` (13 fichiers, **131 tests** dans `.venv` ; **108 passed + 4 skipped** avec le python
Hermes sans torch). `ruff check` : 0 erreur ; `ruff format --check` : 0. Commits atomiques.
Sections détaillées : `docs/SYNTHESE-V2.md`, `docs/JUDGE.md`, `docs/LABELS.md`,
`docs/FEATURES.md`, `docs/CONVENTIONS.md`, `docs/CODE_REVIEW.md`.

**Bugs corrigés** (revue de code, 2026-12-23) :
- `features/fx_features.py` RSI : `ag / al.replace(0, nan)` → NaN quand aucune baisse → corrigé
  en division directe (al=0 ⇒ RSI=100) ; test `test_rsi_all_up_is_100`.
- `features/fx_features.py` `is_last_bar_week` : `dow==4 & hour==21` (hiver seulement) →
  `hour >= 20` (couvre close été/hiver).
- `_time_features` : `to_period("M")` sur index tz-aware → warning → `tz_localize(None)` avant.
- `a1_mhtn/run.py` `rebuild_summary` : `glob("*.json")` lisait aussi le fichier diagnostic
  (KeyError 'config') → filtré `A1-*.json`.
- tests : boucle morte, assertion no-op, sémicolons, imports inutiles.
- `a3` : `masked_ce` cast `target.long()` (int8 → Long) ; `summarize` attend `int` ppy
  (int(...) // stride).

**Repro** : A1-E11 rejoué 2× → **métriques identiques** (comparaison JSON) ; rejeu A2/A3 :
**NON MESURÉ** (non rejoué ; seeds torch fixées) ; hold-out : jamais lu (grep `DEV_END` dans
A1/A2/A3).

**Incohérences/limites connues** :
- README A1 : « 19 412 paramètres » = C=32 (benchmark) alors que la config utilise C=16 →
  **8 180 / 8 436**.
- README A3 : « ~4 000 paramètres » → exact **5 252 / 5 380**.
- Le même nom de fichier `dataset.py` existe pour A1 (fenêtres) et A2 (tenseur 3D) ; A3 importe
  `load_panel3d` de A2 (couplage inter-approches).
- **Aucun screening IC / aucune importance de features / aucune baseline ML tabulaire.**
- **Aucun tuning d'hyperparamètres** (12 essais par approche, budget pré-enregistré) ; A1
  max 6 epochs, A2 max 10, A3 30 itérations.
- Multi-tâches : la perte n'est pas décomposée par composante dans les rapports.
- Pas de vol-targeting, pas de contrôle de turnover dans A1/A2 ; `turnover/jour` > 1 pour
  plusieurs essais (ex. A1-E02 3,26/j ; A2-E03 5,99/j ; A3-E03 2,41/j).
- `LABELS_STATS.json` / `docs/LABELS.md` : statistiques calculées sur **tout l'échantillon**
  (incl. holdout, uniquement pour la distribution du parquet) — pour cet audit, les stats du §4
  ont été **recalculées sur DEV seulement**.
- `is_rollover` = heure 21 UTC fixe, sessions UTC fixes (DST non modélisée).
- **Réutilisable tel quel** : `socle/` (engine, costs, metrics, walkforward, registry, config),
  `features/fx_features.py`, `labels/fx_labels.py`, `tools/run_baselines.py`,
  `data/panels/fx_{1h,4h}.parquet` (DEV tronqué par `socle/config.py`), tests associés.
- **À refaire** : screening de signal (IC, baseline linéaire), features exogènes, labels
  alternatifs, calibration/hyperparamètres, contrôle du turnover ; le hold-out reste intact.
