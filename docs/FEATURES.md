# FEATURES — OROCHI FX intraday (M2)

Implémentation : `features/fx_features.py`, fonction `build_features(panel, tf, panel_1h=None)`.
Sorties (hors git, `data/features/`) :

| fichier | lignes | features | calcul |
|---|---:|---:|---:|
| `fx_1h_features.parquet` | 1 856 977 | **96** | 40 s |
| `fx_4h_features.parquet` | 481 699 | **100** | 10 s |

Reproduction : `PY="...python-3.14.9..."; "$PY" tools/build_features.py` → `reports/FEATURES_BUILD.json`.
Dtype : float32. Clé : (`ts`, `symbol`).

## Règles communes

- **Causalité** : toute fenêtre se termine à **t** (inclusive) — aucune donnée > t n'est utilisée.
  Vérifié par test de perturbation du futur (choc prix ×1,7 / volume ×5 / spread ×2,5 après t ⇒ Δ = 0 exact).
- **Fenêtres** : exprimées en barres du TF.
  - 1h → `ret_ks = 1,2,4,8,12,24,48,72,168,336,720` ; `ma_ws = 24,96,168,720` ; `boll_ws = 24,96,168` ;
    `vol_ws = 12,24,48,96,168` ; `sigma_w = 96` ; `atr_w = 24` ; `pk_ws = range_ws = (24,168)` ;
    `mom_w = 96` ; `vov_w = 720` ; `volz_w = 6240` ; `spread_med_w = 24` ; `spread_z_w = tv_w = 168` ;
    `cs_ks = strength_ks = (24,168)` ; `beta_w = corr_w = 168` ; `rsi_w = 14`.
  - 4h → `ret_ks = 1,2,3,6,12,18,42,84,180` ; `ma_ws = 6,24,42,180` ; `boll_ws = 6,24,42` ;
    `vol_ws = 3,6,12,24,42` ; `sigma_w = 24` ; `atr_w = 6` ; `pk_ws = range_ws = (6,42)` ;
    `mom_w = 24` ; `vov_w = 180` ; `volz_w = 1560` ; `spread_med_w = 6` ; `spread_z_w = tv_w = 42` ;
    `cs_ks = strength_ks = (6,42)` ; `beta_w = corr_w = 42` ; `rsi_w = 14`.
- **NaN** : part globale ≈ 0,5 %. Trois sources : (a) **warm-up** (fenêtre incomplète) ;
  (b) `strength*` NaN pour **XAUUSD/XAGUSD** (pas de devise de base — NaN structurel, 7,8 %) ;
  (c) `corr_xau` 4,7 % (warm-up). Aucune interpolation.

## Famille 1 — Momentum / tendance (32 features en 1h, 30 en 4h)

| colonnes | formule |
|---|---|
| `ret_{k}` | `close_t / close_{t−k} − 1` |
| `mom_sharpe_{k}` | `ret_k / (σ_t · √k)` — σ_t = std des retours 1 barre sur `sigma_w` barres |
| `ma_gap_{W}` | `log(close_t / SMA_W)` |
| `ma_slope_{W}` | `SMA_W(t) / SMA_W(t − W/4) − 1` |
| `boll_z_{W}` | `(close_t − μ_W) / σ_W` (z-score de prix) |
| `bb_pos_{W}` | `(close_t − min_W) / (max_W − min_W)` (position dans le range, 0–1) |
| `dd_{W}` | `close_t / max_W − 1` (drawdown vs plus haut) |
| `rsi_14` | RSI classique (gain/loss EWM α = 1/14), borné 0–100 |

## Famille 2 — Volatilité / range (20)

| colonnes | formule |
|---|---|
| `vol_{W}` | std des `ret_1` sur W barres |
| `vol_ratio` | `vol_24 / vol_168` (1h) · `vol_6 / vol_42` (4h) |
| `atr_norm` | moyenne du true range sur `atr_w` / close |
| `parkinson_{W}` | `sqrt( mean(ln(H/L)²) / (4 ln 2) )` |
| `gk_{W}` | Garman-Klass : `sqrt( mean(0.5 ln(H/L)² − (2 ln 2 − 1) ln(C/O)²) )` |
| `skew_W`, `kurt_W` | skewness / kurtosis des `ret_1` sur `mom_w` |
| `tail_max_W` | `max |ret_1|` sur `mom_w` |
| `range_{W}` | `(max H_W − min L_W) / close` |
| `bar_range` | `(H − L) / close` |
| `gap` | `open_t / close_{t−1} − 1` |
| `vol_of_vol` | std de `vol_{short}` sur `vov_w` |
| `vol_z_1y` | `(vol_short − mean_1y) / std_1y` (z-score sur `volz_w`) |

## Famille 3 — Microstructure / liquidité (9)

| colonnes | formule |
|---|---|
| `spread_bps` | spread relatif du bar (déjà en bps) |
| `spread_med_{W}`, `spread_z_{W}` | médiane / z-score glissants du spread |
| `ticks` | `log1p(volume)` (volume Dukascopy = nombre de ticks) |
| `tickvol_z`, `tickvol_rel` | z-score de `ticks` / `volume / mean_W(volume)` |
| `amihud` | `|ret_1| / volume` |
| `kyle` | `(H − L) / √volume` |
| `spread_vol_corr` | corr glissante (W) spread × `|ret_1|` |

## Famille 4 — Temps / session (16)

`hod_sin`, `hod_cos` (sin/cos 2π·heure/24) ; `dow_1..dow_4` (lun–jeu, ven = réf) ;
`sess_asia` (22–07 h UTC), `sess_london` (07–16), `sess_ny` (12–22), `sess_overlap` (12–16) ;
`hours_from_week_open` (0 = dim 21:00 UTC), `hours_to_week_close` (120 − hwo) ;
`is_last_bar_week` (vendredi ≥ 20 h UTC — clôture été/hiver), `is_first_bar_week` (dim ≥ 21 h), `is_rollover` (21 h), `month_end_flag`.

## Famille 5 — Cross-section & force des devises (19)

| colonnes | formule |
|---|---|
| `cs_rank_ret_{k}` | rang percentile cross-section (25 instruments) du `ret_k` |
| `cs_z_ret_{k}` | `(ret_k − moyenne_cs) / std_cs` |
| `cs_dispersion_{k}` | std cross-section des `ret_k` (même valeur pour tous à une date) |
| `usd_strength_{k}` | moyenne signée des `ret_k` des paires USD (+ si base USD, − si quote) |
| `base_strength_{k}`, `quote_strength_{k}` | force de la devise base / quote de l'instrument |
| `strength_diff_{k}` | `base_strength − quote_strength` |
| `beta_cs` | bêta glissant (W) de `ret_1` au panier equal-weight |
| `corr_xau` | corrélation glissante (W) de `ret_1` avec XAUUSD |

Force devise c : `mean` des `ret_k` des paires où c est base, (`−` si c est quote) ;
couvre 9 devises (USD EUR GBP JPY CHF AUD NZD CAD SGD). Métaux : `strength*` = NaN (structurel).

## Famille 6 — Multi-échelle 1h → 4h (6 features, 4h uniquement)

Pour chaque barre 4h (les 4 barres 1h du bucket `floor('4h')`) :
`h1_ret_max`, `h1_ret_min` (max/min des `ret_1` horaires) ; `h1_vol` (std) ;
`h1_close_pos` (position de la clôture 4h dans le range des clôtures 1h) ;
`h1_volume_share` (volume de la dernière heure / volume total du bucket) ;
`h1_session` (`heure // 6` de la dernière barre 1h).

## Colonnes exactes

- **1h (96)** : `ret_{1,2,4,8,12,24,48,72,168,336,720}` · `mom_sharpe_{4,24,168}` ·
  `ma_gap_{24,96,168,720}` · `ma_slope_{24,96,168,720}` · `boll_z_{24,96,168}` · `bb_pos_{24,96,168}` ·
  `dd_{24,96,168}` · `rsi_14` · `vol_{12,24,48,96,168}` · `vol_ratio` · `atr_norm` ·
  `parkinson_{24,168}` · `gk_{24,168}` · `skew_W` · `kurt_W` · `tail_max_W` · `range_{24,168}` ·
  `bar_range` · `gap` · `vol_of_vol` · `vol_z_1y` · `spread_bps` · `spread_med_24` · `spread_z_168` ·
  `ticks` · `tickvol_z` · `tickvol_rel` · `amihud` · `kyle` · `spread_vol_corr` · `hod_sin` · `hod_cos` ·
  `dow_{1..4}` · `sess_{asia,london,ny,overlap}` · `hours_from_week_open` · `hours_to_week_close` ·
  `is_last_bar_week` · `is_first_bar_week` · `is_rollover` · `month_end_flag` ·
  `cs_rank_ret_{4,24,168}` · `cs_z_ret_{4,24,168}` · `cs_dispersion_{4,24,168}` ·
  `usd_strength_{24,168}` · `base_strength_{24,168}` · `quote_strength_{24,168}` ·
  `strength_diff_{24,168}` · `beta_cs` · `corr_xau`.
- **4h (100)** : mêmes blocs avec les fenêtres 4h (`ret_{1,2,3,6,12,18,42,84,180}`,
  `mom_sharpe_{1,6,42}`, `ma_ws = 6,24,42,180`, `vol_ws = 3,6,12,24,42`, `cs_ks = strength_ks = (6,42)`, …)
  **+** les 6 colonnes `h1_*`.
