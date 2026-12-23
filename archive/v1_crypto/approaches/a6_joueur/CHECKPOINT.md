# A6 — CHECKPOINT deep-dive « Le Joueur »

## Etat (2026-12-23 ~09:15 UTC) — TERMINE
- Worktree `D:/OROCHI/.worktrees/a6_deep`, branche `deep/a6`.
- **Etape 1 LIT + diagnostic v0 : FAIT** (`LIT.md`, `DIAGNOSTIC.md`, `results/diag_e01_cuda*.json`,
  `results/signal_scan.json`, `results/overlay_scan.json`).
- **Etape 2 donnees : FAIT** — `src/data.py` : features v2 (21) causales, z cross-section.
- **Etape 3 tuning inner : FAIT** — `tune_inner_v2.json` (15 configs) + `tune_inner_v2_stage2.json`
  (12 configs), 12 folds × 2 seeds, fenêtres 270/7/87 dans le train ; `anchor_inner.py` :
  mom_VT10 inner **0.953** (DD 0.163) vs meilleur PPO inner 0.580.
- **Sélection finale (inner seulement)** : `select_inner.py` -> `results/selection_inner.json` ;
  critère argmax `val_sharpe_pooled` ; gagnant `v2_sm0.2_pr0.5_vt10_it60` :
  `ppo_kwargs {"smooth": 0.2, "prior_scale": 0.5, "prior_idx": 7, "iterations": 60}`,
  `overlay {"vt_target": 0.10, "vt_lookback": 30, "vt_cap": 2.0, "vt_floor": 0.2}`.
- **A6-E03 pré-enregistré** dans `trials.jsonl` (n_trials = 3, chaîne valide) AVANT le run OOS.
- **Run OOS complet** : 24 folds × 5 seeds (120 tâches, CPU 12 workers), 379 s,
  `results/run_e03.log`, `results/final_weights.npz`, `results/a6_results_v2.json`.

## Résultat A6-E03 (dev ≤ 2026-05-31, OOS 2085 j)
- Sharpe **0.79995**, t **1.91**, DSR **0.869** (n=3) / **0.239** (n=116 cumulé), maxDD **0.424**,
  ×2 **0.761**, turnover **0.072**, total +309 %, vol 41 %/an.
- Portes : échoue Sharpe (0.79995<0.8), t (1.91<2), DSR (local et cumulé), maxDD (0.424≥0.25),
  ×2 (0.761<0.8) ; passe turnover, bat tsmom_30/random, 3/3 sous-périodes positives.
- Seeds : 0.533–0.620 (médiane 0.593, σ 0.034) ; ensemble 0.800.
- Décomposition : brut +4.57, frais −0.44, funding reçu +4.85, net +8.98 bps/j.
- Poids : overlap 0.905 avec le prior momentum, corr `mom` 0.905 ; HHI 0.037, max|w| 8.8 %.
- **Écart d'implémentation** : le VT par seed est annulé par `renorm_rows` sur la moyenne
  des seeds (gross seed post-VT 0.45 → ensemble 1.00 ; raw 0.795 vs overlay 0.800) ;
  par invariance d'échelle Sharpe/t/DSR/×2 inchangés, seul le maxDD aurait baissé.
- **VERDICT : NO-GO** (n_trials A6 = 3 ; n_trials cumulé projet = 116). Hold-out non lu.

## Livrables finaux
`REPORT.md` v2, `README.md`, `reports/A6.json` (enrichi : selection_inner, analysis, vt_effective),
`reports/A6.md`, `results/e03_analysis.json`, `analyze_e03.py`. 16 tests verts.
Aucune étape restante ; budget OOS : 1 essai utilisé sur 2.
