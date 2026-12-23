# A6 — CHECKPOINT deep-dive « Le Joueur »

## Etat (2026-12-23, debut deep-dive)
- Worktree : `D:/OROCHI/.worktrees/a6_deep`, branche `deep/a6` (base : merge v0 `e1e0546`).
- v0 (rapport `approaches/a6_joueur/REPORT.md`, `n_trials = 2`) : NO-GO.
  Meilleur essai **A6-E01** : Sharpe OOS 0.798, t 1.91, DSR 0.918, maxDD 0.612,
  Sharpe ×2 0.262, turnover 0.632/j, total +168 %, 2085 j (2020-09-14 → 2026-05-30).
  A6-E02 : Sharpe 0.537, maxDD 0.509, ×2 −0.133, turnover 0.816.
- Seuils OBJECTIVE : Sharpe ≥ 0.8, t ≥ 2, DSR ≥ 0.95 (n_trials total), maxDD < 0.25,
  ×2 ≥ 0.8, turnover ≤ 1.0, ≥ 2/3 sous-périodes positives, ≥ 3 seeds.

## Constats techniques initiaux (24/12)
- Bench : un entrainement PPO fold-seed (365 j, K≈33–50, 40 it.) =
  **36.7 s sur CUDA** mais **13.7 s sur CPU 1 thread** (petits tenseurs, overhead
  kernel launch). 16 cœurs disponibles → entrainement parallèle par folds sur CPU :
  run complet 24 folds × 3 seeds ≈ **2 min** au lieu de 40 min.
  (RNG différent CPU vs CUDA → chiffres non identiques bit-à-bit à v0, mais même code,
  mêmes seeds ; le diagnostic rejoue E01 sur CPU.)
- `r_net` journalier ~ 1e-4 ; la pénalité `risk_aversion=1.0 * r_net²` ~ 1e-8 → **nulle**.
  Le v0 n'a donc AUCUN contrôle de risque effectif → maxDD 0.61 cohérent.
- Décomposition implicite v0 (si turnover 0.632, coût 6 bps/j) : drag coûts ≈ 13.8 %/an ;
  écart x1−x2 = 0.536 Sharpe ⇒ vol annualisée implicite ≈ 25.7 % ; Sharpe brut ≈ 1.34.

## Prochaine étape
1. Rejouer E01 (CPU parallèle) et sauver poids/rendements → diagnostic (gross/net,
   sous-périodes, concentration, expositions features, overlays post-hoc).
2. LIT.md.
3. Implémentation v2 (features étendues, reward risque réel, execution smoothing/cap,
   vol targeting, nested tuning, tests) + essais pré-enregistrés.
