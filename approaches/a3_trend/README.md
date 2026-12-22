# A3 — Le Trend (Deep Momentum Network)
**Idée.** Un LSTM lit 60 jours de features causales par perp (rendement, volatilité, volume, funding,
pression taker), produit un score par (date, symbole) converti en poids long-short market-neutral
(`|w|_1 = 1`), entraîné directement par une **perte Sharpe différentiable nette de coûts**
(taker 5 bps + slippage 1 bp, funding) + pénalité de turnover (Lim, Zohren & Roberts 2019).
**Protocole.** Panel `crypto_1d` + `funding_1d` (`D:/OROCHI/data`), **tronqué au 2026-05-31 UTC**
(hold-out 2026-06-01 → 2026-12-21 jamais touché). Univers juge : top 50 par volume quote médian 30 j,
historique ≥ 30 j, `|w|=1` renormalisé chaque jour. Walk-forward purgé train 365 / test 90 / embargo 7
(24 folds, OOS dev = 2 086 jours, 2020-09-14 → 2026-05-31), **un modèle neuf par fold**. Coûts juge
6 bps sur turnover + funding ; stress ×1.5 / ×2 ; métriques `summarize_metrics`, DSR déflaté `n_trials`.
**Features (5, fenêtre 60 j, causales).** `ret1_z` (ret 1 j borné ±50 %, z transverse par date),
`vol20_z` (log vol 20 j, z transverse), `vol_z` (z temporel 30 j de `log1p(quote_volume)`), `fund_z`
(z temporel 30 j du funding), `taker_z` (z temporel 20 j de `taker_buy_base/volume`). Aucune statistique
globale : rolling passé + transverse même-date uniquement.
**Modèle.** `LSTM(5 → 32, 1 couche, dropout 0.1) → Linear(32 → 1)` ; `u = tanh(score)` centré sur les
éligibles puis normalisé `|w|_1 = 1` ; perte `−Sharpe_annualisé(r_net) + λ·mean|Δw|`,
`r_net = w·fwd_ret − 0.0006·|Δw| − w·funding`. Adam lr 1e-3, wd 1e-5, 80 epochs full-batch, grad clip
1.0, seed 42+k. Tenseurs limités aux couples (date, symbole) éligibles avec 60 j d'historique
(≈ 43 × 365 par fold) pour tenir sur la GTX 1660 Ti 6 Go (≈ 105 s pour les 24 folds).
**Essais & résultat.** `A3-E01` (config principale) : Sharpe net OOS 0.548, t 1.31, DSR 0.788
(n_trials=2), maxDD 0.453, turnover 0.539, Sharpe ×2 0.073 → **NO-GO**. `A3-E02` (turnover pénalisé :
coût d'entraînement 66 bps, 50 epochs) : Sharpe −0.174 → NO-GO. Détails et 3 raisons de ne pas croire :
`REPORT.md` ; résultat machine : `reports/A3.json`.
**Reproduire.** `PY313 -m approaches.a3_trend.run --out reports/A3.json` (≈ 105 s, GPU ; `--cpu` aussi).
Tests : `PY313 -m pytest approaches/a3_trend/tests -q` (13 tests, dont causalité et décalage 1 bar).
