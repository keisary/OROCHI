# S0 — baselines (DEV ≤ 2021-12-31)

Rééquilibrage **quotidien** (poids calculés à la dernière barre du jour) · coûts ½ spread réel + 0,5 bp slippage · stress ×2 · pas de vol-target.

## 1h

| baseline | Sharpe | t | vol ann | maxDD | total | turnover/bar | frais (bps/bar) | Sharpe ×2 | gross Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tsmom_5j | -1.58 | -4.19 | 0.042 | -0.396 | -37.6 % | 0.036 | 0.086 | -2.83 | -0.31 |
| tsmom_20j | -1.33 | -3.51 | 0.040 | -0.324 | -31.5 % | 0.026 | 0.063 | -2.29 | -0.36 |
| random_weights | -4.15 | -10.98 | 0.028 | -0.553 | -55.2 % | 0.076 | 0.173 | -7.43 | -0.23 |
| equal_weight_long | -0.85 | -2.26 | 0.034 | -0.221 | -18.9 % | 0.016 | 0.045 | -1.66 | -0.04 |

## 4h

| baseline | Sharpe | t | vol ann | maxDD | total | turnover/bar | frais (bps/bar) | Sharpe ×2 | gross Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tsmom_5j | -1.18 | -3.16 | 0.042 | -0.325 | -30.2 % | 0.107 | 0.236 | -2.05 | -0.29 |
| tsmom_20j | -0.90 | -2.42 | 0.039 | -0.241 | -23.0 % | 0.060 | 0.139 | -1.45 | -0.35 |
| random_weights | -3.94 | -10.59 | 0.027 | -0.540 | -53.9 % | 0.274 | 0.637 | -6.97 | -0.29 |
| equal_weight_long | 0.07 | 0.18 | 0.033 | -0.069 | 1.2 % | 0.001 | 0.004 | 0.05 | 0.09 |
