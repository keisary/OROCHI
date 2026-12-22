# OROCHI — rapport quotidien (2026-12-22, court)

## Phase 1 — DONE
- Socle : schema, PanelStore, BinanceAdapter, DukascopyStore, Universe, CostModel,
  métriques (sharpe, t, maxDD, turnover, DSR, PBO CSCV), walk-forward purgé, moteur panel,
  contrôles, baselines, registre d'essais hashé.
- Données : `crypto_1d` (517 perps, 2019-09-08 → 2026-12-22, 507 500 barres), `funding_1d`
  (514 360 lignes), `duka_1d` (93 instruments Dukascopy).
- Tests : 46 passed (`pytest tests -q`).

## S0 baselines — DEV ONLY 2019-09-08 → 2026-05-31 (hold-out exclu)
Top-50 liquide (volume quote médian 30 j), OOS walk-forward (n=2086 j), net de coûts, n_trials=6.

| baseline | Sharpe | t | DSR | maxDD | turnover |
|---|---|---|---|---|---|
| tsmom_30 | 0.74 | 1.77 | 0.68 | 0.49 | 0.18 |
| equal_weight | 0.31 | 0.74 | 0.29 | 0.95 | 0.02 |
| tsmom_90 | 0.23 | 0.54 | 0.23 | 0.88 | 0.11 |
| carry_7 | 0.25 | 0.59 | 0.24 | 1.00 | 0.22 |
| reversal_5 | −0.16 | −0.38 | 0.05 | 0.89 | 0.45 |
| random_5_5 | −0.24 | −0.57 | 0.03 | 0.99 | 1.29 |

Enseignement : sans filtre de liquidité, le carry brut affichait Sharpe 1.7 mais était
porté par des micro-caps (DEXEUSDT ±80 %/jour) → univers top-50 volumique obligatoire.

## Phase 2 — en cours
- 9 worktrees + branches `approach/aN`, 9 briefs (`docs/briefs/A1..A9.md` + COMMON.md),
  9 builders lancés en parallèle (délégations deleg_33ee601c, deleg_5b13e731, deleg_d2855060).

## Correctif protocole (2026-12-22 02:05 UTC)
- Le hold-out 2026-06-01 → 2026-12-21 était inclus dans la 1re version de S0 et dans la
  fenêtre walk-forward par défaut. Corrigé : `tools/run_baselines.py --dev-end 2026-05-31`
  (défaut), S0 recalculé dev-only, et message `steer` envoyé aux 9 builders :
  « tronque le panel à ts ≤ 2026-05-31 pour toute évaluation ».
- Les chiffres S0 de référence sont désormais : tsmom_30 Sharpe 0.74 / t 1.77 ; random −0.24.

## Suite
- réception des 9 REPORT.md → revue → merge sur main → hold-out unique 2026-06-01→2026-12-21 → reports/FINAL.md.
