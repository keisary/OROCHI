# OROCHI — rapport quotidien (2026-12-22, court)

## Phase 1 — DONE
- Socle : schema, PanelStore, BinanceAdapter, DukascopyStore, Universe, CostModel,
  métriques (sharpe, t, maxDD, turnover, DSR, PBO CSCV), walk-forward purgé, moteur panel,
  contrôles, baselines, registre d'essais hashé.
- Données : `crypto_1d` (517 perps, 2019-09-08 → 2026-12-22, 507 500 barres), `funding_1d`
  (514 360 lignes), `duka_1d` (93 instruments Dukascopy).
- Tests : 46 passed (`pytest tests -q`).

## S0 baselines (top-50 liquide, OOS walk-forward, net de coûts, n_trials=6)
| baseline | Sharpe | t | DSR | maxDD | turnover |
|---|---|---|---|---|---|
| tsmom_30 | 0.80 | 2.00 | 0.76 | 0.49 | 0.18 |
| equal_weight | 0.25 | 0.63 | 0.06 | 0.96 | 0.05 |
| carry_7 | 0.24 | 0.61 | 0.05 | 0.54 | 0.20 |
| reversal_5 | −0.18 | −0.46 | 0.01 | 0.86 | 0.44 |
| random_5_5 | −0.88 | −2.25 | 0.00 | 0.99 | 1.98 |

Enseignement : sans filtre de liquidité, le carry brut affichait Sharpe 1.7 mais était
porté par des micro-caps (DEXEUSDT ±80 %/jour) → univers top-50 volumique obligatoire.

## Phase 2 — en cours
- 9 worktrees + branches `approach/aN`, 9 briefs (`docs/briefs/A1..A9.md` + COMMON.md),
  9 builders lancés en parallèle (délégations deleg_33ee601c, deleg_5b13e731, deleg_d2855060).

## Suite
- réception des 9 REPORT.md → revue → merge sur main → hold-out unique 2026-06-01→2026-12-21 → reports/FINAL.md.
