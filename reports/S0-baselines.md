# OROCHI — S0 baselines (panel crypto 1d)

Dates : 2019-09-08 -> 2026-12-21 (2662 jours) ; 517 symboles ; n_trials=6.
Univers eligible : top 50 par volume quote median 30 j, historique >= 30 j (poids renormalises |w|=1 chaque jour).
Walk-forward purgé : train 365 / test 90 / embargo 7 (OOS = union des fenêtres test, 2290 jours).
Coûts : taker 5 bps + slippage 1 bp sur le turnover ; funding journalier facturé aux poids.

| baseline | n | Sharpe net | t | DSR | maxDD | turnover | total return | Sharpe x1.5 | Sharpe x2 |
|---|---|---|---|---|---|---|---|---|---|
| equal_weight | 2290 | 0.248 | 0.62 | 0.249 | 0.956 | 0.025 | -0.644 | 0.244 | 0.241 |
| tsmom_30 | 2290 | 0.800 | 2.00 | 0.759 | 0.491 | 0.179 | 5.577 | 0.768 | 0.736 |
| tsmom_90 | 2290 | 0.119 | 0.30 | 0.159 | 0.889 | 0.110 | -0.516 | 0.099 | 0.080 |
| reversal_5 | 2290 | -0.180 | -0.45 | 0.040 | 0.903 | 0.446 | -0.868 | -0.256 | -0.332 |
| carry_7 | 2290 | 0.243 | 0.61 | 0.237 | 0.997 | 0.223 | -0.859 | 0.221 | 0.199 |
| random_5_5 | 2290 | -0.880 | -2.20 | 0.000 | 1.000 | 1.285 | -1.000 | -1.021 | -1.162 |

Note : `random_5_5` change 5 longs / 5 shorts chaque jour (turnover eleve) ; `equal_weight` est long-only ; `nochange` (0 position) n'est pas compté dans n_trials.
