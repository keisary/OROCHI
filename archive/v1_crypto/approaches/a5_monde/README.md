# A5 — Le Monde (monde synthétique conditionnel + stress adversaire)

Idée : un générateur de rendements cross-section conditionné par régime (vol haute/basse ×
tendance) sert (a) d'augmentation d'entraînement d'un modèle supervisé et (b) de générateur
de scénarios adverses pour éprouver `tsmom_30` et `carry_7`.

Protocole (panel tronqué ≤ 2026-05-31 ; hold-out 2026-06-01→2026-12-21 jamais utilisé)
- matrice dense 30 actifs (top volume, complets depuis 2020-11-02), fenêtres 20 j × 30 ;
- régimes causaux (4 classes) : vol20 haute/basse vs médiane rolling 365 j × tendance 20 j ;
- E01 validation (train 2023, test 2024 S1) : faits stylisés (kurtosis, ACF(|r|), corr
  croisée, vol) + TSTR (HistGB sur synthétique → test réel vs TRTR) ; candidats DDPM léger
  (PCA k=64 + normalisation vol par fenêtre), WGAN-GP conditionnel, bootstrap par blocs
  conditionnel (repli) ; seuils pré-enregistrés ;
- E02/E03 : HistGradientBoosting (7 features prix : ret_1/3/7/14/20, vol_7/20 ; label
  z-score J+1) en walk-forward purgé 365/90/7, réel pur vs réel + synthétique 1:1 ;
- E05/E06 : même test avec score = moyenne glissante causale 5 j (turnover réduit) ;
- E04 : 40 scénarios × 4 régimes (120 j = 30 burn-in + 90 éval) → distribution des Sharpe
  `tsmom_30` / `carry_7` (couts socle 5+1 bps, funding bootstrap).

Univers / coûts / juge : règle COMMON (top-50 volume, taker 5 bps + slippage 1 bp, funding journalier, walk-forward purgé, DSR avec n_trials = count_trials) ; `n_trials = 6`.

Fichiers : `src/data.py`, `features.py`, `generator.py` (WGAN-GP / DDPM-PCA / bootstrap),
`validation.py`, `trading.py`, `adversary.py` ; `run.py` ; `tests/` (24 tests dont
no-lookahead) ; `trials.jsonl` ; `results/a5_results.json` ; `REPORT.md`.
Commande : `"$PY313" -m approaches.a5_monde.run --out reports/A5.json`
