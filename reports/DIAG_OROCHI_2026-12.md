# Diagnostic complet OROCHI v2 — 2026-12 (Parties A, B, C)

*Diagnostic exploratoire — **hors registre** (`registry/trials.jsonl` reste à 35 essais).*
*Périmètre : **DEV uniquement (≤ 2021-12-31)**. Le hold-out 2022-01-01 → 2026-12-18 n'a été ni lu ni chargé.*

Scripts : `diagnostics/a1_l1_floor.py`, `a2_ic_screen.py`, `a3_a2e11.py`, `a4_ml_baselines.py`, `b1_loss_decomp.py`, `b4_cuda_bench.py`, `tools/ingest_exogenous.py` → JSON : `reports/diag/*.json`.

## 0. Résumé exécutif

- **A1 (queue L1)** : skew −969,5 / kurt 985 564 ne viennent **pas** d'un bug mais de la division par σ_t≈0 pendant le peg EURCHF (2015-01-15 : σ=2,8e-5 → L1=−5177,9) et de vrais chocs macro (flash crash JPY 2019-01-02, Brexit, or, élection UK). Un **plancher σ = q10 par symbole** réduit kurt 985 543 → 12 338 (h=1) et std 5,09 → 1,14 ; l'EWMA long n'aide guère (kurt 636 486, skew −700). Plancher + winsor ±3 = cible saine.
- **A2 (screening IC)** : signal **mean-reversion** partout — |IC| max ≈ 0,043 (1h, `ret_1` à h=1) ; la famille momentum a **0 % de signes positifs** à tous les horizons ; |IC| ≈ 0,02–0,04 aux horizons longs (dd_*, base_strength_*, ma_gap_*). 56 paires de features |r|>0,90 (1h) / 44 (4h) = doublons. IC vs L3 plus faibles (max 0,028).
- **A3 (A2-E11)** : reproduction exacte (SR 0,357 ; folds identiques). XAGUSD pèse **+254 bps net** (+472 bruts −218 frais, 46 % du brut mangé) ; sans XAGUSD SR 0,357→0,275 ; **pondération inverse au spread : SR 0,439** ; 2020 porte tout (+9,5 %), 2019/2021 négatifs ; bande de non-trading ne rend rien (θ=0,02 → 0,359, θ≥0,05 → pire).
- **A4 (ML tabulaire)** : Ridge/ElasticNet/LightGBM sur `L1cs` ont un **IC OOS positif** aux horizons courts (≈ 0,011–0,018) et un **brut positif** (0,7–1,0) à h=4h (1h) mais un **net très négatif** (−5,6 à −8,9) car le turnover est énorme (rebalance toute les h barres) ; le brut retombe à ≈0 aux horizons 24–48 h. Hors XAGUSD, tout devient moins mauvais.
- **B1 (loss multitâche)** : la baisse de la perte de validation vient **majoritairement de L3 et L5** (A1-E01 : L1 −23 %, L3 −42 %, L5 −35 % ; A2-E01 : L1 −16 %, L3 −55 %, L5 −29 %) — pas de la tête directionnelle L1.
- **B2** : paramètres corrigés dans les READMEs (A1 8 180/8 436 ; A2 12 756 (+75 156 pour d=64) ; A3 5 252/5 380). **B3** : A3 PPO-PF **abandonné** ; spec `TCN/Patch → CGAT` écrite (`docs/REFONTE-SPATIO-TEMPORELLE.md`). **B4** : CUDA activé (torch 2.14.1+cu126, GTX 1660 Ti) — ×1,8–2,0 sur les petits modèles (voir §B4).
- **C (exogènes)** : 28 séries téléchargées (FRED : DGS2/DGS10/VIXCLS/DTWEXBGS + 8 rendements 10Y OECD ; SKULD : S&P 500, or, argent, WTI, Brent, cuivre ; CFTC COT 10 marchés : USD index, EUR, JPY, GBP, CHF, CAD, AUD, NZD, or, argent) — couverture DEV **100 %** après alignement causal ; manifeste `data/exog/MANIFEST.json`.

## Partie A — Diagnostic de signal & anomalies

### A1. Queue extrême de L1 — cause et plancher de volatilité

**Cause exacte** (les 8 pires `l1_1` bruts, 1h) :

| symbole | timestamp | σ_t | l1_1 brut | l1_1 avec plancher | événement |
|---|---|---:|---:|---:|---|
| EURCHF | 2015-01-15 08:00 | 2.8e-05 | -5177.9 | -368.7 | fin du peg EURCHF (CHF shock) |
| GBPCHF | 2015-01-15 08:00 | 0.000946 | -248.3 | -248.3 | CHF shock |
| USDCHF | 2015-01-15 08:00 | 0.00131 | -109.5 | -109.5 | CHF shock |
| AUDJPY | 2019-01-02 21:00 | 0.00138 | -26.0 | -26.0 | flash crash JPY (vacances japonaises) |
| XAUUSD | 2015-07-20 00:00 | 0.00104 | -22.3 | -22.0 | flash crash or |
| EURJPY | 2015-06-26 20:00 | 0.00115 | -21.8 | -21.8 | Grèce / risk-off |
| XAUUSD | 2021-08-06 20:00 | 0.0021 | -21.4 | -21.4 | gold flash (payrolls) |
| GBPJPY | 2019-01-02 21:00 | 0.00144 | -21.1 | -21.1 | flash crash JPY |

→ σ_t ≈ 0 **uniquement pour EURCHF le 15/01/2015** (la fenêtre de 96 barres est entièrement dans la période de peg à 1,20 : vol quasi nulle). Les autres extrêmes sont de **vrais chocs** (la vol passée ne les anticipe pas). Ce n'est donc pas « les heures creuses » qui dominent, même si plusieurs extrêmes tombent à 20–21 h UTC (ouverture asiatique, jours fériés).

**Comparaison avant/après** (plancher σ_fl = max(σ_t, q10_symbole(σ)) ; EWMA span=4W) :

*1h* — σ : min 2.79e-05, q10 6.05e-04, médiane 9.96e-04, q99 3.99e-03 ; planchers par symbole ∈ [3.66e-04, 1.76e-03] ; 10 % des barres touchées.

| h | std brut | min brut | skew brut | kurt brut | ‖x‖>3 brut | std plancher | min plancher | skew plancher | kurt plancher | ‖x‖>3 plancher | std EWMA | skew EWMA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.09 | -5177.9 | -969.5 | 985543 | 1.70 % | 1.14 | -368.7 | -40.9 | 12338 | 1.62 % | 2.19 | -699.9 |
| 4 | 4.85 | -2614.4 | -485.0 | 248157 | 1.69 % | 1.12 | -186.2 | -18.0 | 2845 | 1.59 % | 2.14 | -351.4 |
| 8 | 4.65 | -1738.5 | -339.8 | 122128 | 1.60 % | 1.11 | -133.4 | -12.0 | 1340 | 1.49 % | 2.10 | -246.0 |
| 24 | 4.72 | -1183.3 | -204.6 | 45176 | 1.25 % | 1.12 | -97.4 | -8.8 | 630 | 1.13 % | 2.22 | -151.1 |
| 48 | 4.27 | -881.0 | -149.9 | 25231 | 1.26 % | 1.14 | -68.9 | -6.8 | 356 | 1.10 % | 2.23 | -106.7 |
| 120 | 3.29 | -562.2 | -99.9 | 12499 | 1.33 % | 1.15 | -43.6 | -4.2 | 136 | 1.16 % | 2.02 | -62.2 |
| 240 | 2.35 | -332.9 | -74.7 | 7780 | 1.45 % | 1.11 | -30.5 | -1.8 | 45 | 1.28 % | 1.62 | -41.3 |

*4h* — σ : min 4.37e-05, q10 1.08e-03, médiane 1.89e-03, q99 7.66e-03 ; planchers par symbole ∈ [6.58e-04, 3.02e-03] ; 10 % des barres touchées.

| h | std brut | min brut | skew brut | kurt brut | ‖x‖>3 brut | std plancher | min plancher | skew plancher | kurt plancher | ‖x‖>3 plancher | std EWMA | skew EWMA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.29 | -3278.2 | -503.5 | 262361 | 2.34 % | 1.20 | -211.3 | -20.6 | 3533 | 2.15 % | 3.11 | -441.2 |
| 2 | 5.86 | -2302.6 | -356.1 | 132582 | 2.24 % | 1.18 | -149.4 | -12.4 | 1442 | 2.04 % | 2.91 | -306.0 |
| 6 | 6.58 | -1591.6 | -210.4 | 46182 | 1.88 % | 1.20 | -103.8 | -10.2 | 786 | 1.63 % | 3.21 | -185.9 |
| 12 | 6.55 | -1175.1 | -151.0 | 23990 | 1.89 % | 1.22 | -78.1 | -8.2 | 470 | 1.60 % | 3.27 | -132.6 |
| 30 | 5.16 | -700.3 | -103.0 | 11749 | 1.93 % | 1.22 | -49.4 | -4.9 | 177 | 1.60 % | 2.91 | -80.5 |
| 60 | 3.70 | -436.6 | -88.3 | 9057 | 2.02 % | 1.19 | -35.3 | -2.3 | 64 | 1.74 % | 2.27 | -62.3 |

**Conclusion A1** : le plancher q10 par symbole réduit kurt de 985 543 → 12 338 (1h, h=1) et std 5,09 → 1,14 ; EWMA long insuffisant. Les queues restantes sont des **chocs réels** (à traiter par winsor ±3, déjà appliqué aux cibles des modèles : std après winsor = 0,955). Le parquet principal `data/labels/fx_*_labels.parquet` **n'est pas modifié** : les labels avec plancher sont recalculés à la volée par `diagnostics/diag_common.py::build_labels_ext`.

### A2. Screening univarié (IC Spearman) — L1cs (plancher σ) et L3

**Méthode** : features normalisées comme les modèles (z-score cross-section par date ±3, NaN→0) ; labels L1cs avec plancher σ q10 ; IC Spearman par année (2015–2021) puis moyenne ; horizons étendus 1h {1,4,8,24,48,120,240} barres, 4h {1,2,6,12,30,60} barres (= 4h…240h).

**1h** — synthèse par horizon :

| h | max ‖IC‖ L1cs | % features ‖IC‖>0,01 | IC moyen famille momentum | % signes positifs momentum | IC moyen autres | max ‖IC‖ L3 | % ‖IC‖>0,01 L3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0429 | 16 % | -0.0124 | 6 % | -0.0013 | 0.0165 | 17 % |
| 4 | 0.0254 | 14 % | -0.0093 | 0 % | -0.0003 | 0.0221 | 23 % |
| 8 | 0.0191 | 8 % | -0.0076 | 0 % | 0.0004 | 0.0211 | 25 % |
| 24 | 0.0131 | 6 % | -0.0061 | 0 % | 0.0014 | 0.0158 | 16 % |
| 48 | 0.0189 | 11 % | -0.0078 | 0 % | 0.0016 | 0.0152 | 4 % |
| 120 | 0.0278 | 51 % | -0.0181 | 0 % | 0.0016 | 0.0185 | 7 % |
| 240 | 0.0359 | 57 % | -0.0225 | 0 % | 0.0020 | 0.0275 | 10 % |

**1h** — 15 meilleures features stables (score = max_h |IC moyen| × cohérence de signe) :

| # | feature | best h | score | h=1 | h=4 | h=8 | h=24 | h=48 | h=120 | h=240 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `ret_1` | 1 | 0.0429 | -0.0429 | -0.0254 | -0.0183 | -0.0057 | -0.0027 | -0.0044 | -0.0045 |
| 2 | `ret_2` | 1 | 0.0373 | -0.0373 | -0.0246 | -0.0191 | -0.0060 | -0.0033 | -0.0061 | -0.0067 |
| 3 | `dd_96` | 240 | 0.0359 | -0.0104 | -0.0091 | -0.0078 | -0.0098 | -0.0144 | -0.0264 | -0.0359 |
| 4 | `mom_sharpe_4` | 1 | 0.0302 | -0.0302 | -0.0203 | -0.0167 | -0.0031 | -0.0016 | -0.0065 | -0.0085 |
| 5 | `dd_168` | 240 | 0.0294 | -0.0087 | -0.0091 | -0.0090 | -0.0120 | -0.0154 | -0.0272 | -0.0344 |
| 6 | `ret_4` | 1 | 0.0292 | -0.0292 | -0.0197 | -0.0164 | -0.0041 | -0.0023 | -0.0062 | -0.0079 |
| 7 | `cs_z_ret_4` | 1 | 0.0292 | -0.0292 | -0.0197 | -0.0164 | -0.0041 | -0.0023 | -0.0062 | -0.0079 |
| 8 | `cs_rank_ret_4` | 1 | 0.0290 | -0.0290 | -0.0197 | -0.0162 | -0.0036 | -0.0017 | -0.0065 | -0.0080 |
| 9 | `base_strength_168` | 240 | 0.0282 | -0.0029 | -0.0042 | -0.0043 | -0.0050 | -0.0033 | -0.0171 | -0.0282 |
| 10 | `ma_gap_96` | 240 | 0.0277 | -0.0086 | -0.0070 | -0.0053 | -0.0074 | -0.0112 | -0.0232 | -0.0323 |
| 11 | `ret_72` | 240 | 0.0273 | -0.0043 | -0.0039 | -0.0036 | -0.0079 | -0.0141 | -0.0226 | -0.0318 |
| 12 | `ret_720` | 240 | 0.0271 | -0.0022 | -0.0038 | -0.0058 | -0.0127 | -0.0189 | -0.0278 | -0.0317 |
| 13 | `bb_pos_96` | 240 | 0.0271 | -0.0100 | -0.0068 | -0.0034 | -0.0016 | -0.0059 | -0.0209 | -0.0316 |
| 14 | `boll_z_96` | 240 | 0.0268 | -0.0094 | -0.0059 | -0.0024 | -0.0024 | -0.0065 | -0.0227 | -0.0313 |
| 15 | `mom_sharpe_168` | 240 | 0.0250 | -0.0044 | -0.0056 | -0.0062 | -0.0080 | -0.0087 | -0.0245 | -0.0292 |

**4h** — synthèse par horizon :

| h | max ‖IC‖ L1cs | % features ‖IC‖>0,01 | IC moyen famille momentum | % signes positifs momentum | IC moyen autres | max ‖IC‖ L3 | % ‖IC‖>0,01 L3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0258 | 14 % | -0.0099 | 0 % | -0.0025 | 0.0161 | 14 % |
| 2 | 0.0226 | 12 % | -0.0080 | 0 % | -0.0010 | 0.0209 | 22 % |
| 6 | 0.0129 | 7 % | -0.0076 | 0 % | 0.0011 | 0.0135 | 10 % |
| 12 | 0.0186 | 9 % | -0.0085 | 0 % | 0.0017 | 0.0133 | 3 % |
| 30 | 0.0288 | 51 % | -0.0185 | 0 % | 0.0013 | 0.0176 | 4 % |
| 60 | 0.0370 | 56 % | -0.0245 | 0 % | 0.0012 | 0.0232 | 13 % |

**4h** — 15 meilleures features stables (score = max_h |IC moyen| × cohérence de signe) :

| # | feature | best h | score | h=1 | h=2 | h=6 | h=12 | h=30 | h=60 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `dd_24` | 60 | 0.0368 | -0.0100 | -0.0080 | -0.0100 | -0.0134 | -0.0250 | -0.0368 |
| 2 | `dd_42` | 60 | 0.0317 | -0.0101 | -0.0096 | -0.0129 | -0.0155 | -0.0282 | -0.0370 |
| 3 | `base_strength_42` | 60 | 0.0294 | -0.0050 | -0.0038 | -0.0060 | -0.0046 | -0.0172 | -0.0294 |
| 4 | `rsi_14` | 60 | 0.0289 | -0.0094 | -0.0067 | -0.0066 | -0.0075 | -0.0226 | -0.0338 |
| 5 | `ret_180` | 60 | 0.0280 | -0.0049 | -0.0044 | -0.0101 | -0.0186 | -0.0288 | -0.0327 |
| 6 | `ma_gap_24` | 60 | 0.0278 | -0.0083 | -0.0061 | -0.0075 | -0.0095 | -0.0221 | -0.0324 |
| 7 | `bb_pos_24` | 60 | 0.0276 | -0.0081 | -0.0041 | -0.0022 | -0.0050 | -0.0196 | -0.0322 |
| 8 | `ret_18` | 60 | 0.0272 | -0.0038 | -0.0020 | -0.0066 | -0.0120 | -0.0213 | -0.0317 |
| 9 | `boll_z_24` | 60 | 0.0269 | -0.0075 | -0.0039 | -0.0029 | -0.0049 | -0.0209 | -0.0314 |
| 10 | `mom_sharpe_1` | 1 | 0.0258 | -0.0258 | -0.0222 | -0.0074 | -0.0040 | -0.0073 | -0.0100 |
| 11 | `cs_z_ret_1` | 1 | 0.0254 | -0.0254 | -0.0226 | -0.0090 | -0.0047 | -0.0073 | -0.0095 |
| 12 | `ret_1` | 1 | 0.0254 | -0.0254 | -0.0226 | -0.0090 | -0.0047 | -0.0073 | -0.0095 |
| 13 | `cs_rank_ret_1` | 1 | 0.0254 | -0.0254 | -0.0222 | -0.0081 | -0.0038 | -0.0070 | -0.0094 |
| 14 | `ret_12` | 60 | 0.0237 | -0.0046 | -0.0031 | -0.0066 | -0.0058 | -0.0189 | -0.0277 |
| 15 | `ma_slope_24` | 60 | 0.0236 | -0.0068 | -0.0085 | -0.0124 | -0.0160 | -0.0221 | -0.0330 |

**Colinéarité** :
- 1h : 56 paires |r|>0,90 impliquant 37 features ; top : `ret_4`↔`cs_z_ret_4` (1.0), `ret_24`↔`cs_z_ret_24` (1.0), `ret_168`↔`cs_z_ret_168` (1.0), `parkinson_168`↔`gk_168` (0.9975), `parkinson_24`↔`gk_24` (0.9916), `atr_norm`↔`parkinson_24` (0.9856)
- 4h : 44 paires |r|>0,90 impliquant 36 features ; top : `ret_1`↔`cs_z_ret_1` (1.0), `ret_6`↔`ma_slope_6` (1.0), `ret_6`↔`cs_z_ret_6` (1.0), `ret_42`↔`cs_z_ret_42` (1.0), `ma_slope_6`↔`cs_z_ret_6` (1.0), `parkinson_42`↔`gk_42` (0.9949)

**Momentum vs mean-reversion** : la famille momentum (ret_*, mom_sharpe_*, ma_gap_*, ma_slope_*, boll_z_*, bb_pos_*, dd_*, rsi_*) a un IC **négatif partout** (0 % de signes positifs à h≥4 en 1h et à tous les h en 4h) → le signal est **mean-reversion** (achat des baisses, vente des hausses) ; `ret_1` a l'IC le plus fort à h=1 (−0,043 en 1h, −0,025 en 4h). Aux horizons longs (120–240 h), l'IC des features de tendance/écart (`dd_*`, `ma_gap_*`, `base_strength_*`) reste négatif (~−0,03). Les features « autres » (vol, microstructure, temps, cross-section) ont un IC moyen ≈ 0.

### A3. Décomposition de A2-E11 (4h, SR 0,357) par instrument et par année ; re-tests

Reproduction : folds identiques au rapport (`[-0.2517, 1.4151, -0.7929, 0.6047, -0.0349, 0.5335, 2.1294, -2.5047, 1.2344]`) ; SR net 0.357 (publié 0,3578), brut 0.991, ×2 -0.273, turnover 0.098/bar, frais 0.154 bps/bar, total 6.15 %.

| instrument | net (bps) | brut (bps) | frais (bps) | ‖w‖ moyen | Sharpe contrib |
|---|---:|---:|---:|---:|---:|
| GBPCAD | -295 | -245 | 49 | 0.039 | -1.59 |
| AUDCAD | -129 | -74 | 55 | 0.039 | -0.82 |
| EURGBP | -127 | -90 | 37 | 0.044 | -0.70 |
| GBPCHF | -111 | -65 | 46 | 0.041 | -0.58 |
| GBPAUD | -87 | -41 | 46 | 0.040 | -0.42 |
| … | | | | | |
| EURJPY | 180 | 203 | 23 | 0.037 | 1.19 |
| EURNZD | 193 | 247 | 54 | 0.042 | 0.95 |
| NZDUSD | 208 | 258 | 50 | 0.041 | 0.95 |
| GBPJPY | 222 | 256 | 34 | 0.042 | 0.97 |
| XAGUSD | 254 | 472 | 218 | 0.041 | 0.32 |

**XAGUSD** : net **+254 bps**, brut +472 bps, frais −218 bps (**46 % du brut**), poids moyen |w|=0.041, Sharpe contrib 0.32. Somme des 25 actifs : net 631 bps, brut 1749 bps. Autres paires chères : AUDCAD -129 bps net, EURNZD 193 bps net.

**Par année** (folds test 6 mois ; 2017 et 2021 partiels) :

| année | barres | total | Sharpe |
|---|---:|---:|---:|
| 2017 | 1206 | -0.12 % | -0.04 |
| 2018 | 1610 | 1.66 % | 0.58 |
| 2019 | 1611 | -2.79 % | -0.82 |
| 2020 | 1615 | 9.48 % | 1.62 |
| 2021 | 1208 | -1.77 % | -0.62 |

**Re-tests** :

| variante | Sharpe net | brut | ×2 | turnover/bar | frais bps/bar | t | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| base (réf.) | 0.357 | 0.991 | -0.273 | 0.098 | 0.154 | 0.77 | 6.15 % |
| sans_XAGUSD | 0.275 | 0.893 | -0.339 | 0.099 | 0.129 | 0.59 | 4.02 % |
| inv_spread | 0.439 | 1.070 | -0.187 | 0.102 | 0.128 | 0.95 | 6.45 % |

**EMA des scores + no-trade band** (grille α × θ ; Sharpe net / turnover par bar) :

| α \ θ | 0.0 | 0.02 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| 1.0 | 0.357 / 0.098 | 0.359 / 0.093 | 0.281 / 0.073 | -0.055 / 0.034 | -0.063 / 0.003 |
| 0.5 | 0.217 / 0.062 | 0.182 / 0.055 | 0.098 / 0.038 | 0.297 / 0.017 | 0.214 / 0.001 |
| 0.25 | -0.026 / 0.039 | -0.128 / 0.032 | -0.217 / 0.021 | -0.339 / 0.009 | -0.020 / 0.001 |
| 0.1 | -0.257 / 0.021 | -0.393 / 0.014 | -0.482 / 0.008 | -0.208 / 0.003 | -0.031 / 0.001 |

→ **aucun gain systématique** : la meilleure combinaison hors grille vide est α=0,5 θ=0,10 (0,297, turnover 0,017) ou θ=0,02 α=1 (0,359, identique à la base). Les bandes plus larges détruisent le Sharpe (−0,055 à θ=0,10 avec α=1) : le signal tourne vite et sa valeur est dans le turnover ; il n'y a pas de « bruit de turnover » récupérable par lissage.

**Baselines S0 sans XAGUSD** : tsmom_5j SR -1.11 (brut -0.33) ; tsmom_20j SR -0.87 (brut -0.38) ; random_weights SR -3.26 (brut 0.08) ; equal_weight_long SR -0.02 (brut -0.01)

### A4. Plancher ML tabulaire (Ridge / ElasticNet / LightGBM) — cible `L1cs` uniquement

Même découpage que A1/A2 : `purged_folds(dates, h=max(natifs))` (9 folds DEV), purge additionnelle h+2, échantillonnage 1 date / h barres ; features normalisées ±3 ; cible L1cs (plancher σ) winsorisée ±3 ; early stopping : aucun (modèles linéaires/GBM standard, 300 arbres, lr 0,05).

**1h** :

| h (barres) | modèle | IC OOS | Sharpe brut | Sharpe net | ×2 | turnover/bar | frais bps/bar | net sans XAG |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | ridge | 0.0157 | 0.732 | -5.890 | -11.998 | 0.2689 | 0.461 | -4.200 |
| 4 | enet | 0.0184 | 1.029 | -5.581 | -11.680 | 0.2781 | 0.475 | -3.911 |
| 4 | lgbm | 0.0111 | 0.909 | -7.461 | -14.922 | 0.2930 | 0.466 | -6.543 |
| 24 | ridge | -0.0076 | -0.014 | -1.560 | -3.054 | 0.0542 | 0.106 | -1.379 |
| 24 | enet | -0.0081 | -0.069 | -1.604 | -3.087 | 0.0541 | 0.107 | -1.392 |
| 24 | lgbm | 0.0085 | 0.383 | -1.582 | -3.458 | 0.0568 | 0.098 | -1.482 |
| 48 | ridge | 0.0049 | 0.305 | -0.859 | -1.999 | 0.0341 | 0.079 | -0.541 |
| 48 | enet | 0.0071 | 0.310 | -0.843 | -1.972 | 0.0339 | 0.080 | -0.483 |
| 48 | lgbm | 0.0090 | 0.373 | -1.007 | -2.348 | 0.0324 | 0.063 | -0.640 |
| 120 | ridge | 0.0135 | -0.023 | -0.871 | -1.703 | 0.0207 | 0.057 | -0.249 |
| 120 | enet | 0.0154 | -0.042 | -0.882 | -1.707 | 0.0206 | 0.057 | -0.262 |
| 120 | lgbm | 0.0336 | 0.681 | -0.110 | -0.891 | 0.0171 | 0.039 | 0.243 |

**4h** :

| h (barres) | modèle | IC OOS | Sharpe brut | Sharpe net | ×2 | turnover/bar | frais bps/bar | net sans XAG |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | ridge | 0.0156 | 0.858 | -6.110 | -12.882 | 1.0300 | 1.835 | -4.760 |
| 1 | enet | 0.0170 | 1.010 | -5.914 | -12.631 | 1.0671 | 1.872 | -4.773 |
| 1 | lgbm | 0.0099 | 0.450 | -8.879 | -17.742 | 1.1778 | 1.920 | -8.112 |
| 6 | ridge | -0.0037 | -0.420 | -1.764 | -3.056 | 0.1920 | 0.355 | -1.336 |
| 6 | enet | -0.0058 | -0.399 | -1.707 | -2.968 | 0.1898 | 0.348 | -1.363 |
| 6 | lgbm | 0.0062 | 0.526 | -1.272 | -2.997 | 0.2156 | 0.348 | -1.126 |
| 12 | ridge | -0.0017 | -0.289 | -1.092 | -1.875 | 0.1052 | 0.197 | -0.896 |
| 12 | enet | 0.0007 | -0.198 | -0.991 | -1.764 | 0.1047 | 0.194 | -0.806 |
| 12 | lgbm | 0.0005 | -0.222 | -1.220 | -2.179 | 0.1108 | 0.178 | -1.098 |
| 30 | ridge | -0.0386 | -1.034 | -1.350 | -1.662 | 0.0454 | 0.083 | -0.930 |
| 30 | enet | -0.0403 | -1.048 | -1.362 | -1.671 | 0.0454 | 0.083 | -0.946 |
| 30 | lgbm | -0.0103 | -0.216 | -0.626 | -1.033 | 0.0463 | 0.073 | -0.770 |

→ Un **IC OOS réel mais minuscule** (0,011–0,018 à h court) est capté par les modèles linéaires ; le **brut est positif** à h=4 (1h, 0,73–1,03) et h=1 (4h, 0,86–1,01), mais le **net est massacré par les frais** (turnover énorme : rebalance toutes les h barres ; −5,6 à −8,9) ; à h=120 (1h) LightGBM garde IC 0,034, brut 0,68, net −0,11 (×2 −0,89). Les horizons 24–48 h sont plats (|IC| ≤ 0,01, brut ≈ 0).

## Partie B — Entraînement A1/A2 & refonte

### B1. Décomposition de la loss multitâche (fold 0)

**A1-E01** (1h, fold 0) — train ‖ valid par époque :

| ep | train L1 | train L3 | train L5 | train total | valid L1 | valid L3 | valid L5 | valid total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.4937 | 0.9544 | 1.2404 | 3.6885 | 0.7925 | 0.7160 | 0.9144 | 2.4228 |
| 1 | 1.0864 | 0.8087 | 0.8233 | 2.7183 | 0.7600 | 0.6425 | 0.8491 | 2.2517 |
| 2 | 1.0540 | 0.7867 | 0.7856 | 2.6263 | 0.7510 | 0.6270 | 0.8420 | 2.2200 |
| 3 | 1.0372 | 0.7768 | 0.7670 | 2.5810 | 0.7455 | 0.6194 | 0.8289 | 2.1939 |
| 4 | 1.0331 | 0.7725 | 0.7559 | 2.5616 | 0.7420 | 0.6127 | 0.8234 | 2.1781 |
| 5 | 1.0245 | 0.7675 | 0.7494 | 2.5414 | 0.7351 | 0.6083 | 0.8247 | 2.1681 |

Baisse valid (2.423 → 2.168, Δ=-0.255) : L1 -0.057 (23 %) · L3 -0.108 (42 %) · L5 -0.090 (35 %) ; test après best epoch : L1 0.730, L3 0.590, L5 1.088.

**A2-E01** (4h, fold 0) — train ‖ valid par époque :

| ep | train L1 | train L3 | train L5 | train total | valid L1 | valid L3 | valid L5 | valid total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.4293 | 1.3295 | 1.2851 | 4.0439 | 1.0938 | 1.3220 | 1.1343 | 3.5502 |
| 1 | 1.2940 | 1.2531 | 1.0951 | 3.6422 | 1.0451 | 1.2400 | 0.9792 | 3.2642 |
| 2 | 1.2342 | 1.1880 | 1.0003 | 3.4224 | 1.0261 | 1.1659 | 0.9018 | 3.0938 |
| 3 | 1.2096 | 1.1252 | 0.9573 | 3.2922 | 1.0101 | 1.1003 | 0.8678 | 2.9782 |
| 4 | 1.1895 | 1.0711 | 0.9276 | 3.1883 | 0.9957 | 1.0422 | 0.8572 | 2.8952 |
| 5 | 1.1785 | 1.0230 | 0.8943 | 3.0959 | 0.9906 | 0.9893 | 0.8583 | 2.8383 |
| 6 | 1.1711 | 0.9804 | 0.8677 | 3.0192 | 0.9873 | 0.9395 | 0.8674 | 2.7942 |
| 7 | 1.1651 | 0.9428 | 0.8523 | 2.9603 | 0.9788 | 0.8929 | 0.8769 | 2.7486 |
| 8 | 1.1595 | 0.9029 | 0.8376 | 2.9000 | 0.9653 | 0.8510 | 0.8777 | 2.6940 |
| 9 | 1.1447 | 0.8749 | 0.8298 | 2.8494 | 0.9519 | 0.8147 | 0.8701 | 2.6367 |

Baisse valid (3.550 → 2.637, Δ=-0.914) : L1 -0.142 (16 %) · L3 -0.507 (56 %) · L5 -0.264 (29 %) ; test après best epoch : L1 1.185, L3 0.857, L5 0.894.

→ **la loss baisse surtout grâce à L3 (CE) et L5 (vol)** ; la tête L1 (celle qui sert à trader) ne contribue que 16–23 % de la baisse → le modèle apprend la structure des barrières et la vol, pas la direction.

### B2. Correction de doc — nombres de paramètres réels

| modèle | README avant | corrigé |
|---|---|---|
| A1 MHTN (C=16, F=96 / 100) | 19 412 | **8 180 / 8 436** (19 412 = variante C=32) |
| A2 CGAT (d=32, 2 têtes, 2 couches, F=96) | ~12 700 | **12 756** ; d=64, 4 têtes : **75 156** |
| A3 PPO-PF (F=96 / 100, H=32) | ~4 000 | **5 252 / 5 380** (H=64 : 14 596) |

### B3. A3 abandonné + spécification de la refonte `TCN/Patch → CGAT`

A3 PPO-PF est **abandonné en l'état** : 12 essais, aucun positif (meilleur −0,02), turnover non maîtrisé. La spec technique de la refonte est dans `docs/REFONTE-SPATIO-TEMPORELLE.md` : entrée patchs temporels + features de régime globales non centrées ; cible unique L1cs (ou rang cross-section) ; L5 sorti dans un module de sizing/risque séparé ; loss différentiable IC ou Sharpe net avec pénalité de coût par actif `c_i |Δw_i|` ; ensemble de 5–10 seeds obligatoire.

### B4. CUDA (GTX 1660 Ti)

torch 2.14.1+cu126 · `torch.cuda.is_available()` = **True** · device = NVIDIA GeForce GTX 1660 Ti · VRAM 6442.1 Mo

| modèle | CPU (ms/pas) | GPU (ms/pas) | speedup GPU/CPU |
|---|---:|---:|---:|
| A1_MHTN | 18.9 | 9.6 | ×1.98 |
| A2_CGAT | 17.7 | 9.8 | ×1.81 |

_Note : le .venv a été basculé de torch 2.16.0+cpu vers la dernière wheel CUDA disponible pour cp313 (2.14.1+cu126) ; 131 tests repassent en 28 s (vs 56 s). Les modèles étant petits (8k–13k paramètres), le gain est limité à ×1,8–2,0 sur ce lot ; il serait plus fort sur des batches plus gros (TCN/CGAT de la refonte).

Voir `reports/diag/b4_cuda_bench.json` pour le détail.

## Partie C — Données exogènes (ingestion causale)

Téléchargées par `tools/ingest_exogenous.py` → fichiers bruts `data/exog/raw/`, manifeste `data/exog/MANIFEST.json` (couverture mesurée **sur DEV uniquement**).

| série | source | freq | première | dernière | n obs DEV | couverture DEV | règle anti-leakage |
|---|---|---|---|---|---:|---:|---|
| fred_DGS2 | FRED DGS2 | daily | 1976-06-01 | 2026-12-22 | 11394 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_DGS10 | FRED DGS10 | daily | 1962-01-02 | 2026-12-22 | 14986 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_VIXCLS | FRED VIXCLS | daily | 1990-01-02 | 2026-12-23 | 8062 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_DTWEXBGS | FRED DTWEXBGS | daily | 2006-01-02 | 2026-12-18 | 4013 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_IRLTLT01DEM156N | FRED/OECD | monthly | 1956-05-01 | 2026-11-01 | 788 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_IRLTLT01JPM156N | FRED/OECD | monthly | 1989-01-01 | 2026-11-01 | 396 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_IRLTLT01GBM156N | FRED/OECD | monthly | 1960-01-01 | 2026-11-01 | 744 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_IRLTLT01CHM156N | FRED/OECD | monthly | 1955-01-01 | 2026-11-01 | 804 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_IRLTLT01CAM156N | FRED/OECD | monthly | 1955-01-01 | 2026-11-01 | 804 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_IRLTLT01AUM156N | FRED/OECD | monthly | 1969-07-01 | 2026-11-01 | 630 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_IRLTLT01NZM156N | FRED/OECD | monthly | 1970-01-01 | 2026-11-01 | 623 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| fred_IRLTLT01EZM156N | FRED/OECD | monthly | 1970-01-01 | 2026-01-01 | 624 | 1.0 | disponible à date + lag (daily: J+1 ; monthly: +30 j ≈ mois suivant) |
| skuld_SP500_proxy | SKULD 1d USA500.IDX-USD | daily | 2012-01-16 | 2026-12-18 | 2582 | 1.0 | barre quotidienne du jour d → utilisable à partir de d+1 |
| skuld_GOLD | SKULD 1d XAU-USD | daily | 2003-05-05 | 2026-12-18 | 4855 | 1.0 | barre quotidienne du jour d → utilisable à partir de d+1 |
| skuld_SILVER | SKULD 1d XAG-USD | daily | 2014-07-25 | 2026-12-18 | 1929 | 1.0 | barre quotidienne du jour d → utilisable à partir de d+1 |
| skuld_WTI | SKULD 1d LIGHT.CMD-USD | daily | 2011-11-10 | 2026-12-18 | 2622 | 1.0 | barre quotidienne du jour d → utilisable à partir de d+1 |
| skuld_BRENT | SKULD 1d BRENT.CMD-USD | daily | 2010-12-02 | 2026-12-18 | 2838 | 1.0 | barre quotidienne du jour d → utilisable à partir de d+1 |
| skuld_COPPER | SKULD 1d COPPER.CMD-USD | daily | 2012-03-01 | 2026-12-18 | 2543 | 1.0 | barre quotidienne du jour d → utilisable à partir de d+1 |
| cot_USD_INDEX | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_EUR | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_JPY | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_GBP | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_CHF | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_CAD | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_AUD | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_NZD | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2022-02-01 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_GOLD | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |
| cot_SILVER | CFTC Socrata 6dca-aqww | weekly | 2014-12-02 | 2026-12-21 | 369 | 1.0 | observation mardi → disponible vendredi 15:30 ET → utilisé à partir du lundi 00:00 UTC suivant |

**Décalages de publication (anti-leakage)** :
- FRED quotidien (DGS2, DGS10, VIXCLS, DTWEXBGS) : valeur du jour d disponible après clôture → décalée de **+1 jour** avant alignement (`date + 1 j`, puis ffill sur les dates FX).
- FRED/OECD mensuel (IRLTLT01*) : observation du mois M publiée vers le 10–15 du mois M+1 → **décalage de 30 jours** (≈ 1 mois).
- COT (CFTC) : `report_date` = **mardi** d'observation ; publication **vendredi 15:30 ET** (20:30 UTC hiver, 19:30 UTC été) → utilisé à partir du **lundi 00:00 UTC suivant** (conservateur).
- SKULD 1d (S&P 500, or, argent, WTI, Brent, cuivre) : barre du jour d → utilisable à partir de **d+1**.
- ⚠️ Les noms de contrats COT changent (p. ex. « BRITISH POUND STERLING » → « BRITISH POUND » en 2022, « U.S. DOLLAR INDEX » → « USD INDEX ») : agrégation par date ; les séries restent continues.
- ⚠️ Couverture 100 % = après ffill sur les dates de trading FX DEV (2 189 jours) — les valeurs brutes sont plus rares (hebdo/mensuel).

## Conclusions et priorités

1. **Réparer la cible** : plancher σ q10 par symbole (adopté dans les diagnostics) + winsor ±3. Le skew résiduel est fait de chocs macro réels, non d'un artefact.
2. **Le signal existe mais est minuscule et mean-reversion** (IC ≈ 0,02–0,04). Il est capté par la régression linéaire (IC OOS 0,016–0,018 à h court, brut 0,7–1,0) mais **détruit par les frais** au rythme de rebalance actuel.
3. **Réduire les coûts** : pondération inverse au spread (SR 0,357→0,439 sur A2-E11), exclusion ou traitement à part de XAGUSD (46 % de frais), turnover contraint (mais pas par bande : testé, pire).
4. **Refondre le modèle** selon `docs/REFONTE-SPATIO-TEMPORELLE.md` : cible unique L1cs/rang, loss IC/Sharpe avec coût par actif, L5 dans un module de risque séparé, ensemble 5–10 seeds, features exogènes de C + régime global non centré.
5. **A3 abandonné en l'état.** Le hold-out reste intact (jamais lu) et le registre reste à 35 essais.

