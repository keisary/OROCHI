# A1 — Le Classeur (cross-section supervisé)

**Idée.** Prédire le rendement relatif futur des perps USDT-M avec un modèle supervisé
sur features causales et trader les extrêmes en market-neutral.

**Protocole.** Panel `crypto_1d` + `funding_1d` tronqué au 2026-05-31 (hold-out
2026-06-01 → 2026-12-21 jamais touché). Univers top 50 par volume quote médian 30 j,
historique ≥ 30 j ; walk-forward purgé train 365 / test 90 / embargo 7 (`purged_splits`),
OOS = union des fenêtres test (2086 jours, 2020-09-14 → 2026-05-31). Coûts taker 5 bps
+ slippage 1 bp sur le turnover, funding journalier facturé, stress ×2. 4 essais
pré-enregistrés (`trials.jsonl`, E01-E04) avant toute évaluation OOS.

**Features (20, causales).** `ret_1/3/7/14/30/60/90` (pct_change) ; `vol_7`, `vol_30`,
`range`=(high-low)/close ; `log_qv`, `qv_z30`, `taker_buy_ratio`, `log_trades` ;
`fund_mean_7`, `fund_mean_30`, `fund_z_7`, `fund_prev` (J-1) ; `age` (jours depuis la
1re barre du symbole), `beta_btc` (rolling 30 vs BTC).

**Label.** `fwd_ret_h = close[t+h]/close[t]-1`, h ∈ {1, 7} ; rang cross-sectionnel par
date (pct 0..1) parmi l'univers éligible. Embargo 7 ≥ h (purge OK).

**Modèle.** LightGBM (300 arbres, lr 0.03, leaves 15, min_child 100, subsample/colsample
0.8, λ=1) puis MLP sklearn (64,32). Poids : long top décile / short bottom décile
(|w|=1, dollar-neutre) ; variante w ∝ score démeané.

**Résultats OOS nets.** Meilleur essai pré-enregistré A1-E03 (MLP h=7 déciles) :
Sharpe 0.992, t 2.37, DSR 0.912, maxDD 0.519, ×2 0.468, turnover 1.10. Primaire
A1-E01 (LightGBM h=1 déciles) : Sharpe 0.744, t 1.78. **Verdict : NO-GO** (DSR, maxDD et
×2 non satisfaits). Détail : `REPORT.md`, `reports/A1.json`, `diagnostics.json`.

**Reproduire.** `"$PY" -m approaches.a1_classeur.run --out reports/A1.json` ;
tests : `"$PY" -m pytest approaches/a1_classeur/tests -q` (15 tests).
