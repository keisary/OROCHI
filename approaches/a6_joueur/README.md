# A6 — Le Joueur (PPO pour poids market-neutral sur perps)

**Verdict : NO-GO** (n_trials = 2 ; meilleur essai A6-E01 : Sharpe OOS 0.798, t 1.91,
DSR 0.918, maxDD 0.612, Sharpe ×2 0.262, turnover 0.63/j).

## Idée
Un agent PPO (acteur-critique par actif, sortie `tanh` → poids dollar-neutres |w|₁=1)
lit 9 features cross-section et les poids courants, choisit les poids du lendemain et
reçoit une récompense nette de coûts (6 bps × turnover) et de funding moins λ·r².

## Protocole
Walk-forward purgé 365/90/7 (24 folds), 3 seeds par fold ensemblisés (moyenne des poids
déterministes), univers top-50 volume, DEV ≤ 2026-05-31 (hold-out jamais lu), OOS 2085 j.
Seuils COMMON : Sharpe ≥ 0.8, t ≥ 2, DSR ≥ 0.95, maxDD < 0.25, ×2 ≥ 0.8, bat tsmom_30.

## Fichiers
- `src/data.py` (panel tronqué, univers, 9 features, `Dataset`), `src/env.py` (récompense
  nette, scatter slots→symboles), `src/model.py` (ActorCritic), `src/ppo.py` (PPO maison),
  `src/walkforward.py` (folds, évaluation, verdict).
- `run.py` (pré-enregistrement + run complet), `tests/test_a6.py` (8 tests dont no-lookahead),
  `trials.jsonl`, `REPORT.md`, `results/a6_results.json`.

## Repro
`PY313 -m approaches.a6_joueur.run --out reports/A6.json` (CUDA, ~80 min pour 2 essais).
