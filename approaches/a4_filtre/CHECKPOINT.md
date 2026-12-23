# A4 deep — CHECKPOINT

## État (étape 1-2 : LIT + diagnostic v0) — 2026-12-23

- Branche `deep/a4`, worktree `D:/OROCHI/.worktrees/a4_deep`.
- `LIT.md` écrit (10 réf. : López de Prado AFML ch.3/4/7/10, DSR, PBO, calibration, TSMOM,
  vol targeting, Kelly).
- `diagnose.py` + `diagnostics.json` : reproduction A4-E01 (Sharpe 0.996, t 2.38, DSR 0.974,
  maxDD 0.725, ×2 0.781, turnover 0.598) et analyse.

### Diagnostic v0 (ce qui tue l'approche)
1. **Book concentré** : 4.85 noms/jour investi (médiane 3, p10 1, p90 12) ; **32 % des jours
   investis = 1 seul nom**, 49 % ≤ 2 noms ; max|w| moyen 0.62 ; HHI 0.56. Cause : sizing
   ∝ (p − 0.55) puis renormalisation |w|=1 sur les seuls titres au-dessus du seuil.
2. **maxDD 0.725** : pic 2021-11-30 → creux 2022-04-18 (récupéré 2023-12-22, 751 j) ; second
   DD 0.495 (2024-03-26 → 2026-04-16, jamais récupéré) ; pires jours : 2021-09-06 (−20.2 %),
   2022-01-20 (−13.9 %), 2024-05-26 (−12.5 %).
3. **Turnover** : 0.598/j ; ~1.03 entrée + 1.03 sortie de nom par jour pour 4.85 noms tenus ;
   churn de seuil (p>0.55 bascule). ×2 coûts → 0.781 < 0.80.
4. **Probabilités sur-confiantes** : p moyen sélectionné 0.652 → win rate 29.2 % ; AUC 0.623 ;
   décile 9 : p 0.58 → win 28.4 % ; décile 0 : p 0.015 → 4.7 %. Le **rang** est bon, l'échelle
   est fausse (Guo et al. 2017) → seuils absolus arbitraires, sizing faussé.
5. **Sous-périodes (A4-E01)** : 2020-09→2022-06 : 1.27 ; 2022-06→2024-06 : 1.49 ;
   **2024-06→2026-05 : 0.060** (tsmom_30 : 1.48 / 0.65 / −0.01). Le momentum est plat depuis
   2024 : plafond structurel, le filtre ne crée pas d'edge.
6. Base rate du label : 18.9 % (stable 15–23 % par année).

### Contrainte DSR (n_trials cumulé) — calculée
Sharpe annuel minimal pour DSR ≥ 0.95 (T=2086) : n=2 → 0.91 ; **n=3 → 1.05 ; n=5 → 1.19 ;
n=8 → 1.30 ; n=10 → 1.35 ; n=20 → 1.49 ; n=40 → 1.61**. Chaque essai en plus coûte cher :
il faut un candidat à Sharpe ≥ ~1.1-1.3, donc viser **peu d'essais, très ciblés**.

### Décision / plan
- Étape 3 (implémentation profonde) :
  1. `src/features.py` : + features de régime/qualité (toutes causales).
  2. `src/portfolio.py` : construction du book plafonné (cap |w_i|), vol targeting (vol
     réalisée 60 j, cible 30-40 %), cap de drawdown (échelle selon DD courant), rebalance
     R jours, hystérésis, sizing calibré.
  3. `src/nested.py` : nested walk-forward (inner split dans les 365 j du train) pour
     choisir hyperparams LightGBM + seuil ; ≥ 3 seeds ; ablations.
  4. trials pré-enregistrés E03+ AVANT chaque évaluation ; `trials.jsonl` ne prend que les
     candidats (ablations/diagnostics à part, documentés).
- Étape 4 : REPORT.md v2, reports/A4.json v2, tests (≥ 5, dont no-lookahead).

### Prochaine commande
`"$PY" -m approaches.a4_filtre.diagnose` (18 s) ; puis coder `src/portfolio.py`.
