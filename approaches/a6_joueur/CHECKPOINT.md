# A6 — CHECKPOINT deep-dive « Le Joueur »

## Etat (2026-12-23 ~09:00 UTC)
- Worktree `D:/OROCHI/.worktrees/a6_deep`, branche `deep/a6`.
- **Etape 1 LIT + diagnostic v0 : FAIT** (`LIT.md`, `DIAGNOSTIC.md`, `results/diag_e01_cuda*.json`,
  `results/signal_scan.json`, `results/overlay_scan.json`).
- **Etape 2 donnees : FAIT** — `src/data.py` : features v2 (21) causales, z cross-section.
- **Etape 3 implémentation v2 : tuning inner TERMINE**
  - `src/env.py` (smooth, cap, reward shaping), `src/model.py` (prior), `src/ppo.py`,
    `src/pipeline.py` (walk-forward parallèle CPU 12 workers, nested inner 270/7/87, VT causal,
    évaluation complète), `tests/` : 16 tests verts.
  - `tune_inner_v2.json` (15 configs × 12 folds × 2 seeds) + `tune_inner_v2_stage2.json`
    (12 configs × 12 folds × 2 seeds) → 27 configs évaluées en validation interne uniquement
    (aucun OOS).
  - `anchor_inner.py` (ancre mom+VT10 sur les mêmes fenêtres inner) : mom_raw 0.947 /
    mom_VT10 **0.953** (DD 0.163, turn 0.061) / mom_VT08 0.980 → le PPO v2 reste SOUS l'ancre.

## Sélection finale (inner seulement, `select_inner.py` -> `results/selection_inner.json`)
- Critère annoncé : argmax `val_sharpe_pooled` (départage turnover croissant).
- **Gagnant : `v2_sm0.2_pr0.5_vt10_it60`** : pooled **0.580**, fold_mean 0.447, fold_med 1.181,
  8/12 folds positifs, turnover 0.046, DD 0.292.
  - `ppo_kwargs` : `{"smooth": 0.2, "prior_scale": 0.5, "prior_idx": 7, "iterations": 60}`
  - `overlay` : `{"vt_target": 0.10, "vt_lookback": 30, "vt_cap": 2.0, "vt_floor": 0.2}`
- 2e : `v2_sm0.2_pr0.5_vt10` (0.565) ; 3e : `v2_sm0.2_pr0.5_vt08` (0.560) ; stage2 (pr 1.5-3.0)
  tous ≤ 0.455 → le prior momentum modéré (0.5) + lissage 0.2 + VT10 dominent.

## Prochaine étape
1. Pré-enregistrer **A6-E03** dans `trials.jsonl` (avant tout OOS) avec cette config.
2. Run complet 24 folds × 5 seeds (pipeline CPU 12 workers, PY313) → `reports/A6.json`.
3. Évaluer (DSR local n=3 ET DSR cumulé projet n=116), `REPORT.md` v2, `reports/A6.md`,
   README, commit final.
