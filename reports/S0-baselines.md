# OROCHI — S0 baselines (panel crypto 1d)

Dates : 2019-09-08 -> 2026-05-31 (2458 jours) ; 500 symboles ; n_trials=6.
Hold-out 2026-06-01 -> 2026-12-21 EXCLU (periode de developpement seule).
Univers eligible : top 50 par volume quote median 30 j, historique >= 30 j (poids renormalises |w|=1 chaque jour).
Walk-forward purgé : train 365 / test 90 / embargo 7 (OOS = union des fenêtres test, 2086 jours).
Coûts : taker 5 bps + slippage 1 bp sur le turnover ; funding journalier facturé aux poids.

| baseline | n | Sharpe net | t | DSR | maxDD | turnover | total return | Sharpe x1.5 | Sharpe x2 |
|---|---|---|---|---|---|---|---|---|---|
| equal_weight | 2086 | 0.308 | 0.74 | 0.287 | 0.948 | 0.025 | -0.509 | 0.305 | 0.302 |
| tsmom_30 | 2086 | 0.741 | 1.77 | 0.680 | 0.491 | 0.182 | 3.554 | 0.708 | 0.676 |
| tsmom_90 | 2086 | 0.228 | 0.54 | 0.225 | 0.875 | 0.111 | -0.266 | 0.208 | 0.189 |
| reversal_5 | 2086 | -0.159 | -0.38 | 0.047 | 0.888 | 0.447 | -0.843 | -0.233 | -0.307 |
| carry_7 | 2086 | 0.248 | 0.59 | 0.241 | 0.997 | 0.219 | -0.609 | 0.219 | 0.189 |
| random_5_5 | 2086 | -0.239 | -0.57 | 0.030 | 0.989 | 1.285 | -0.962 | -0.407 | -0.575 |

Note : `random_5_5` change 5 longs / 5 shorts chaque jour (turnover eleve) ; `equal_weight` est long-only ; `nochange` (0 position) n'est pas compté dans n_trials.
