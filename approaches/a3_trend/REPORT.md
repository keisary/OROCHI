# A3 — Le Trend (Deep Momentum Network) — Rapport d'évaluation

## Verdict : **NO-GO**

Évalué sur l'OOS de développement (dates ≤ **2026-05-31**, hold-out 2026-06-01 → 2026-12-21
jamais lu) : **n_trials = 2** essais pré-enregistrés (`trials.jsonl`, chaîne SHA-256 valide).

## Hypothèse

Lim, Zohren & Roberts (2019) montrent qu'un réseau séquentiel (LSTM) entraîné directement sur
le Sharpe du portefeuille (perte différentiable) bat le momentum temporel classique sur
88 futures, même après 2-3 bps de coûts. Transposition crypto 1d : un LSTM lisant 60 jours de
rendements / volatilité / volume / funding / pression taker par perp, partagé entre symboles,
produit un score dont on tire des poids long-short market-neutral (`|w|_1 = 1`) ; la perte est
le Sharpe annualisé **net de coûts** (6 bps sur turnover + funding) plus une pénalité de turnover.

## Protocole

- **Données** : `crypto_1d` + `funding_1d` (`D:/OROCHI/data`), 402 447 lignes, 500 symboles,
  **2 458 dates du 2019-09-08 au 2026-05-31** ; panel tronqué avant features/labels/splits.
- **Univers juge** : top 50 par `quote_volume` médian 30 j, historique ≥ 30 j, poids renormalisés
  `|w|=1` chaque jour (règle identique à `tools/run_baselines.py::eligibility`).
  Seuls les couples (date, symbole) éligibles avec 60 j d'historique entrent dans le LSTM
  (≈ 43 couples/jour ; 1-2 % des symboles éligibles ont < 60 j et sont exclus du scoring).
- **Features (5, causales)** : `ret1_z` (ret 1 j borné ±50 %, z transverse par date),
  `vol20_z` (log vol 20 j, z transverse), `vol_z` (z temporel 30 j de `log1p(quote_volume)`),
  `fund_z` (z temporel 30 j du funding), `taker_z` (z temporel 20 j de `taker_buy_base/volume`).
  Aucune statistique globale ; fwd_return = `close[t+1]/close[t]-1` (NaN→0).
- **Modèle** : `LSTM(5→32, 1 couche, dropout 0.1) → Linear(32→1)` ; poids
  `u = tanh(score)`, centré sur les éligibles, rezero hors éligibles, normalisé `|w|_1 = 1`.
- **Perte** : `−Sharpe_annualisé(r_net) + λ·mean|Δw|`, `r_net = Σ w·fwd − c·Σ|Δw| − Σ w·funding`,
  `c = 6 bps`, `λ = 0.0005`. Adam lr 1e-3, wd 1e-5, 80 epochs full-batch, grad clip 1.0.
- **Walk-forward purgé** : train 365 / test 90 / embargo 7, **24 folds**, un LSTM neuf par fold
  (seed 42+k). OOS dev = union des fenêtres test = **2 086 jours, 2020-09-14 → 2026-05-31**.
- **Évaluation juge** : `run_panel_backtest` (coûts 6 bps sur turnover, funding journalier),
  stress ×1.5 / ×2, `summarize_metrics`, DSR déflaté par `n_trials`. GPU GTX 1660 Ti, ~105 s.

## Chiffres (OOS dev, net de coûts, 2 086 jours)

| essai | config | Sharpe | t | DSR | maxDD | turnover | ×1.5 | ×2 | total |
|---|---|---|---|---|---|---|---|---|---|
| **A3-E01** | LSTM 32, 80 ep, c_train 6 bps, λ 0.0005 | **0.548** | **1.31** | **0.788** | **0.453** | 0.539 | 0.310 | 0.073 | +0.83 |
| A3-E02 | 50 ep, c_train 66 bps (turnover pénalisé) | −0.174 | −0.42 | 0.176 | 0.838 | 0.166 | −0.223 | −0.271 | −0.54 |
| réf. tsmom_30 | recalculée sur le même OOS dev | 0.741 | 1.77 | — | 0.491 | 0.182 | — | — | — |

Seuils COMMON pour GO : Sharpe ≥ 0.8 ; t ≥ 2 ; DSR ≥ 0.95 ; maxDD < 0.25 ; Sharpe ×2 ≥ 0.8 ;
battre tsmom_30 (réf. 0.80) et random_5_5 (−0.88). **A3-E01 échoue à 6 seuils sur 7**
(seul « bat random_5_5 » passe). DSR E01 avec le seul n=1 aurait été 0.907 — déjà < 0.95 ;
avec n_trials=2 il tombe à 0.788. `reports/A3.json` = A3-E01 avec DSR déflaté n_trials=2.

Lecture des coûts : le stress ×1 → ×2 est quasi linéaire ; pour E01, Sharpe(c) ≈ 1.02 − 0.47·c,
soit un **Sharpe brut ≈ 1.02** et ≈ 0.47 de Sharpe mangé par les coûts à turnover 0.54/jour
(3× tsmom_30). E02 montre l'autre face : en forçant un turnover bas (0.17, comme tsmom_30),
le Sharpe brut devient ≈ −0.08 — il n'y a pas d'alpha « lent » ; le seul signal trouvé est
rapide et fragile, et les coûts le détruisent.

## 3 raisons de ne pas croire ce résultat (dans un sens comme dans l'autre)

1. **Surapprentissage massif.** Le Sharpe d'entraînement des folds E01 est 4.9–8.8 pour un
   Sharpe OOS de 0.55 : le LSTM optimise directement la métrique cible sur 365 jours (~15 000
   séquences, ~5 000 paramètres) et apprend surtout du bruit. L'écart train/OOS est la
   signature d'un ajustement de bruit, pas d'une prime de risque robuste.
2. **Le seul signal positif n'existe qu'avant coûts et dépend du turnover.** E01 ne tient ni
   au stress ×2 (0.073), ni au turnover (0.54/jour), ni au DSR (0.788), ni au maxDD (45 %).
   Le résultat OOS 0.548 n'est pas significatif (t = 1.31) et reste **sous tsmom_30 recalculé
   sur la même fenêtre dev (0.741)** : le réseau ne bat même pas la baseline qu'il devait battre.
3. **Protocole et puissance.** Un seul seed, un seul jeu d'hyperparamètres « principal » ;
   E02 a été choisi après avoir vu E01 (adaptatif, correctement compté dans n_trials=2) et
   ajoute une pénalité de turnover *hors* Sharpe dans E01 (λ=0.0005, négligeable à l'échelle
   du Sharpe) — la spec « turnover penalty » du brief est donc mal calibrée dans l'essai
   principal. Les premiers folds n'ont que 10–20 symboles (2019-2020), et l'absence
   d'ensemble/early-stopping par validation interne rend le résultat très sensible aux seeds.
   Enfin, même le DSR à n=1 (0.907) restait sous 0.95.

## Ce qu'on peut en garder

- Le pipeline (features causales, tenseurs par fold, perte Sharpe différentiable, scatter
  différentiable, backtest juge) est correct, testé (13 tests dont causalité, décalage 1 bar,
  reproductibilité seed) et tourne en ~105 s sur la 1660 Ti.
- Piste : le Sharpe brut ≈ 1.02 de E01 suggère que la représentation LSTM porte un peu de
  signal court-terme, mais à un turnover trop élevé pour les coûts crypto 1d. Un modèle
  d'exécution (rééquilibrage hebdomadaire, poids lissés EMA, contrainte de turnover) ou un
  entraînement multi-seeds/multi-fenêtres serait la suite logique — pas dans cette timebox.

## Repro / fichiers

- `PY313 -m approaches.a3_trend.run --out reports/A3.json` (≈ 105 s ; GPU CUDA).
  E02 : `... --epochs 50 --train-cost-bps 66 --turnover-penalty 0.0`.
- `PY313 -m pytest approaches/a3_trend/tests -q` → 13 tests verts.
- `approaches/a3_trend/src/` (features, model, loss, train, walkforward),
  `approaches/a3_trend/trials.jsonl` (A3-E01, A3-E02), `approaches/a3_trend/results/A3-E01.json`,
  `A3-E02.json`, `reports/A3.json`.
