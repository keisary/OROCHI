# CONVENTIONS — OROCHI FX intraday (v2)

## 1. Données

- **Instruments (25)** : 23 paires FX + XAUUSD + XAGUSD (liste dans `docs/OBJECTIVE.md`).
- **Prix** : `mid = (bid + ask) / 2` ; OHLC mid reconstruits à partir des barres bid et ask ;
  `spread = ask_close − bid_close` conservé à part (coût, jamais signal).
- **Panneaux** : `data/panels/fx_1h.parquet` (1 856 977 lignes), `fx_4h.parquet` (481 699 lignes) — colonnes :
  `ts, symbol, open, high, low, close, volume, bid_close, ask_close, spread, spread_bps` ; `ts` UTC ; tri (ts, symbol).
- **Périodes** : **1h et 4h → 2015-01-01 → 2026-12-18** (le 4h Dukascopy avant 2015 est dégradé — zero-range massif, 15–24 instruments, spreads ≤ 0 — écarté ; cf. `reports/DATA_QUALITY.md`).
- **Split** : `DEV_END = 2021-12-31` ; **les scripts d'approche tronquent physiquement à DEV_END**.
  Le hold-out (2022-01-01 → 2026-12-18) ne vit que dans `tools/run_holdout.py`.
- **Nettoyage** (appliqué dans `tools/build_panels.py`) : fusion inner bid/ask ; **barres à spread ≤ 0 supprimées** (1 barre en 1h, 0 en 4h après 2015) ; pas de doublon ; warm-up 30 jours ignoré par instrument ; aucune interpolation pour l'instant.
- **Couverture** : paires ≥ 99 % des barres de la grille ; métaux (XAU/XAG) ≥ 94 % (pause quotidienne ~21–22 h UTC).
- **Week-ends** : pas de barre samedi/dimanche ; les fenêtres qui traversent le week-end sont
  conservées, avec un drapeau `contient_weekend`.

## 2. Features (~110, toutes causales — fenêtres s'arrêtent à t)

1. **Momentum / tendance** : `ret_k`, `mom_sharpe_k = ret_k/(σ_t√k)`, `ma_gap_W`, `ma_slope_W`,
   `boll_z_W`, `bb_pos_W`, `dd_W`, `rsi_14`.
2. **Volatilité / range** : `vol_W`, `vol_ratio`, `atr_W`, `parkinson_W`, `gk_W`, `skew_W`,
   `kurt_W`, `tail_max_W`, `range_W`, `bar_range`, `gap`, `vol_of_vol`, `vol_pct_1y`.
3. **Microstructure** : `spread_bps`, `spread_med_W`, `spread_z_W`, `tickvol`, `tickvol_rel`,
   `ticks_per_bar`, `amihud`, `kyle_proxy`, `spread_vol_corr`.
4. **Temps / session** : `hod_sin`, `hod_cos`, `dow_1..4`, `sess_asia`, `sess_london`,
   `sess_ny`, `sess_overlap`, `hours_from_week_open`, `hours_to_week_close`,
   `is_last_bar_week`, `is_first_bar_week`, `is_rollover`, `month_end_flag`.
5. **Cross-section / devises** : `cs_rank_ret_k`, `cs_z_ret_k`, `cs_dispersion`, `strength_c`
   (8 devises), `strength_diff`, `usd_strength`, `beta_cs_W`, `corr_xau_W`.
6. **Multi-échelle 1h→4h** : `h1_ret_max`, `h1_ret_min`, `h1_vol`, `h1_close_pos`,
   `h1_volume_share`, `h1_session`.

Lookbacks en durée → barres : 1h = {1,2,4,8,12,24,48,72,168,336,720} ; 4h = {1,2,3,6,12,18,42,84,180}.
Normalisation (pour les modèles neuronaux) : z-score **par date** en cross-section, winsorisé ±3.
Test obligatoire : **perturbation du futur → Δ = 0 exact**.

## 3. Labels

| code | nom | définition |
|---|---|---|
| **L1** | rendement normalisé | $y_t = (mid_{t+h}/mid_t - 1) / (\sigma_t\sqrt{h})$, variante cross-section : $y - \bar y^{cs}_t$ |
| **L3** | triple-barrière | barrières ± $k\,\sigma_t\sqrt{h}$, $k=1{,}5$ ; $+1$ si haute touchée d'abord, $-1$ si basse, $0$ sinon |
| **L5** | vol future | $y = \log \sigma_{t\to t+h}$ |

- horizons : 1h → h ∈ {1,4,8,24} ; 4h → h ∈ {1,2,6,12} ;
- **embargo = h barres (+1)** ; sous-échantillonnage **1 label / h barres** ;
- winsorisation ±3 ; les labels sont bruts (coûts appliqués dans le backtest) ;
- σ_t = écart-type des rendements 1 barre sur W barres (W = 96 sur 1h, 24 sur 4h).

## 4. Backtest (le juge)

- poids `w_t` fixés à la clôture de t (info ≤ t), appliqués au rendement t → t+1 ;
- `net_t = Σ w·r − Σ|Δw|·(½ spread_bps + 0,5 bp) ` ; stress ×2 ;
- walk-forward purgé : train 2 ans / validation interne 3 mois / test 6 mois / embargo h barres ;
  folds chronologiques, OOS = union des fenêtres test ;
- métriques : Sharpe (×√(252×bars/jour)), t, DSR (n_trials cumulés), maxDD, turnover, total ;
- baselines : TSMOM_5j, TSMOM_20j (signe du rendement 5/20 j, quotidien, dollar-neutre), random_weights, equal-weight long ;
- registre `registry/trials.jsonl` : chaîne SHA-256 (`preregister` avant évaluation, `verify_chain`).

## 5. Repro

- seeds fixées (`seed=42` par défaut), même seed → même JSON (rejeu vérifié par l'orchestrateur) ;
- Colab (GPU T4) pour l'entraînement ; tests et socle en local ;
- commande type : `"$PY" -m pytest -q` (depuis `D:/OROCHI`).
