# A6 — Le Joueur (PPO pour poids market-neutral sur perps) — deep-dive v2

**Verdict : NO-GO** (`n_trials = 3` ; cumulé projet 116). Meilleur essai A6-E03 v2 :
Sharpe OOS **0.800**, t **1.91**, DSR **0.869** local (n=3) / **0.239** cumulé (n=116),
maxDD 0.424, Sharpe ×2 0.761, turnover 0.072/j. 5 portes sur 10 échouent.

## Idée
PPO acteur-critique par actif (sortie `tanh` → poids dollar-neutres |w|₁=1) avec prior fixe
sur le momentum composite, lissage d'exécution κ, reward nette (6 bps × turnover + funding)
shaping risque (λ·r²), 21 features cross-section causales, 5 seeds ensemblistés par fold.

## Protocole
Sélection nested dans le train (270 j train / 7 j embargo / 87 j val, 27 configs, aucun OOS) ;
walk-forward purgé 365/90/7, 24 folds × 5 seeds, univers top-50 volume, coûts 5+1 bps + funding,
DEV ≤ 2026-05-31 (hold-out jamais lu), OOS 2085 j. Seuils OBJECTIVE : Sharpe ≥ 0.8, t ≥ 2,
DSR ≥ 0.95, maxDD < 0.25, ×2 ≥ 0.8, turnover ≤ 1, ≥ 2/3 sous-périodes positives.
Limite connue : le vol targeting par seed est annulé par la renormalisation |w|₁=1 de
l'ensemble (gross 1.0, vol 41 %) — signalé dans REPORT.md ; verdict inchangé par invariance
d'échelle (Sharpe/t/DSR/×2 identiques).

## Fichiers
- `LIT.md`, `DIAGNOSTIC.md`, `src/` (data.py 21 features, env.py, model.py, ppo.py, pipeline.py),
  `tests/` (16 tests verts dont no-lookahead), `tune_inner.py`, `anchor_inner.py`,
  `select_inner.py`, `analyze_e03.py`, `run.py`, `trials.jsonl`, `REPORT.md`, `results/`.
- Sorties : `reports/A6.json`, `reports/A6.md`.

## Repro
`PY313 -m approaches.a6_joueur.run --out reports/A6.json` (~6,5 min, 12 workers CPU).