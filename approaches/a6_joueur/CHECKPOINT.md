# A6 — CHECKPOINT deep-dive « Le Joueur »

## Etat (2026-12-23 ~03:30 UTC)
- Worktree `D:/OROCHI/.worktrees/a6_deep`, branche `deep/a6`.
- **Etape 1 LIT + diagnostic v0 : FAIT** (`LIT.md`, `DIAGNOSTIC.md`, `results/diag_e01_cuda*.json`,
  `results/signal_scan.json`, `results/overlay_scan.json`).
- **Etape 2 données : FAIT** — `src/data.py` : features v2 (21) causales, z cross-section :
  ret1/3/7/14/30/60/90, `mom` (comp. 30/60/90), vol7, vol30, volratio, range, taker,
  log_trades, log_qv, qv_rel30, funding, fund_mean7/30, age, beta_btc.
- **Etape 3 implémentation v2 : EN COURS**
  - `src/env.py` : `smooth` (lissage d'exécution), `cap` (projection simplexe plafonné),
    reward shaping `var_scale`, `hhi_penalty`, `dd_penalty`, `turn_penalty`.
  - `src/model.py` : `prior_scale` / `prior_idx` (prior fixe sur `mom`).
  - `src/ppo.py` : hyperparamètres v2 transmis à l'env.
  - `src/pipeline.py` : walk-forward parallèle (CPU, 13 workers), nested tuning inner
    (270/7/87), vol targeting causal, évaluation complète (sous-périodes, décomposition,
    dispersion seeds, verdict 10 critères).
  - `tests/` : 16 tests verts (8 v0 + 8 v2 : features v2 no-lookahead, smoothing, cap,
    reward shaping, vol target causal, seeds, verdict).
- **Tuning inner en cours** : `tune_inner.py` (15 configs × 12 folds × 2 seeds) →
  `results/tune_inner_v2.{json,log}`. AUCUN chiffre OOS calculé pour ces configs.

## Chiffres clés du diagnostic v0 (reproduction exacte CUDA, 0.798311)
- Décomposition : brut +6.38 bps/j, frais −3.79, funding +3.05 reçu, net +5.65 ; vol 25.8 %.
- Sous-périodes : S1 **3.49** (+402 %), S2 **−1.54** (−44 %), S3 **+0.15** (−0.4 %) →
  1/3 positives. MaxDD 0.612 (pic 2022-05-15 → creux 2026-03-01).
- Expositions : taker +0.47, vol7 −0.40, funding −0.35, qv +0.20, ret30 +0.07.
- Seeds CUDA : 0.643 / 0.649 / −0.392 (ensemble 0.798) ; replay CPU : **0.456**.
- Post-hoc overlays E01 : lissage κ=0.5 → 0.922 / DD 0.478 / ×2 0.641 / turn 0.31 ;
  VT → dégrade. Scan overlay momentum composite : VT10 → **1.092 / DD 0.223 / ×2 0.992 /
  turn 0.067 / S1 1.18, S2 0.83, S3 1.26** (cible robuste).

## Décision / prochaine étape
1. Lire `tune_inner_v2.json`, sélectionner LA config finale (nested, sans OOS).
2. Pré-enregistrer A6-E03 dans `trials.jsonl` (avant toute évaluation OOS) — idéalement
   un seul essai OOS pour ne pas gonfler n_trials (DSR ≥ 0.95 exige ≈ 0.90 Sharpe à n=3,
   ≈ 1.14 à n=4, ≈ 1.30 à n=8).
3. `run.py` v2 : run complet 24 folds × 5 seeds + évaluation détaillée → `reports/A6.{json,md}`,
   `REPORT.md` v2, README, commit final.
