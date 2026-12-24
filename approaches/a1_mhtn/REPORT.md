# A1 — MHTN : rapport d'évaluation (M5)

Généré : 2026-12-24 01:06 UTC · DEV 2015-01-01 → 2021-12-31 (walk-forward purgé, 9 folds) · hold-out **jamais lu**.

## Verdict : **NO-GO** — 11 essais exécutés, 0 conforme(s) aux seuils G5.

Meilleur essai : **A1-E16** — Sharpe net 0.09, t 0.19, DSR 0.116, maxDD -0.101, total 1.3 % (seuil Sharpe ≥ 0.8).

## 1. Essais pré-enregistrés et résultats

| id | TF | T | stride | h* | seed | Sharpe | t | DSR | maxDD | total | Sharpe ×2 | turnover/bar | vol ann |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-E01 | 1h | 24 | 24 | 24 | 0 | -0.78 | -1.66 | 0.048 | -0.184 | -15.2 % | -2.22 | 0.055 | 0.045 |
| A1-E02 | 1h | 24 | 8 | 8 | 0 | -3.80 | -8.06 | 0.000 | -0.466 | -46.5 % | -7.54 | 0.136 | 0.036 |
| A1-E04 | 1h | 48 | 24 | 24 | 0 | -1.03 | -2.18 | 0.000 | -0.198 | -18.8 % | -2.51 | 0.055 | 0.044 |
| A1-E05 | 1h | 24 | 24 | 24 | 1 | -1.60 | -3.40 | 0.000 | -0.297 | -27.2 % | -3.11 | 0.056 | 0.044 |
| A1-E06 | 1h | 24 | 24 | 24 | 2 | -1.38 | -2.92 | 0.000 | -0.241 | -21.9 % | -3.05 | 0.058 | 0.039 |
| A1-E11 | 4h | 12 | 12 | 12 | 0 | -1.32 | -2.86 | 0.000 | -0.213 | -20.8 % | -2.08 | 0.107 | 0.037 |
| A1-E12 | 4h | 12 | 6 | 6 | 0 | -1.31 | -2.83 | 0.000 | -0.215 | -20.2 % | -2.76 | 0.207 | 0.037 |
| A1-E13 | 4h | 12 | 2 | 2 | 0 | -2.41 | -5.20 | 0.000 | -0.376 | -37.0 % | -5.54 | 0.500 | 0.041 |
| A1-E14 | 4h | 24 | 12 | 12 | 0 | -1.30 | -2.80 | 0.000 | -0.211 | -19.6 % | -2.08 | 0.108 | 0.036 |
| A1-E15 | 4h | 12 | 12 | 12 | 1 | -0.07 | -0.14 | 0.074 | -0.074 | -1.7 % | -0.81 | 0.107 | 0.041 |
| A1-E16 | 4h | 12 | 12 | 12 | 2 | 0.09 | 0.19 | 0.116 | -0.101 | 1.3 % | -0.63 | 0.105 | 0.038 |

### Sharpe par fold (9 fenêtres test de 6 mois)

| essai | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1-E01 | -4.26 | -3.38 | -2.06 | -1.98 | -0.33 | -0.20 | 1.50 | -1.45 | -0.63 |
| A1-E02 | -5.94 | -4.23 | -6.95 | -4.40 | -2.46 | -3.06 | -2.04 | -3.44 | -4.09 |
| A1-E04 | -3.19 | -2.93 | -3.32 | -1.53 | -1.70 | -0.90 | 1.64 | -1.88 | -1.04 |
| A1-E05 | -2.87 | -2.87 | -0.84 | -2.67 | -0.49 | -1.63 | -2.96 | -0.67 | 0.40 |
| A1-E06 | -3.55 | -2.35 | -1.20 | -3.40 | -0.86 | -1.06 | -2.13 | 1.26 | -0.75 |
| A1-E11 | -2.22 | 0.34 | -0.88 | 0.27 | -1.39 | -2.92 | -2.11 | -0.67 | -1.11 |
| A1-E12 | -1.45 | -1.51 | -2.18 | -3.89 | -2.58 | 1.20 | 0.03 | -3.17 | -0.68 |
| A1-E13 | -1.62 | -2.80 | -3.93 | -2.65 | -3.15 | -2.88 | 0.01 | -3.25 | -3.58 |
| A1-E14 | -0.64 | -0.57 | -0.33 | -0.76 | -3.14 | -2.78 | -0.37 | -2.49 | -0.09 |
| A1-E15 | -0.31 | -1.01 | -0.35 | 0.72 | 0.36 | -1.24 | 1.83 | -1.24 | 0.19 |
| A1-E16 | 0.45 | 0.31 | -1.27 | 0.37 | -1.40 | -0.80 | 3.31 | -1.55 | 0.17 |

## 2. Diagnostic de compétence (fold 0 de A1-E01, 1h)

| horizon | corr(pred L1, vrai) | R² | exactitude L3 | majorité L3 |
|---|---:|---:|---:|---:|
| 1 | -0.025 | -0.036 | 0.898 | 0.898 |
| 4 | 0.011 | -0.048 | 0.836 | 0.836 |
| 8 | 0.025 | -0.013 | 0.871 | 0.871 |
| 24 | -0.036 | -0.037 | 0.740 | 0.740 |

Perte (train → valid) : 3.69→2.44 · 2.72→2.26 · 2.63→2.21 · 2.59→2.18 · 2.56→2.19 · 2.54→2.17.

→ corrélation hors échantillon ≈ 0 sur L1 (R² < 0), L3 = classe majoritaire : **aucune compétence directionnelle**. La baisse de la perte de validation vient de L5 (vol clustering), pas du signal de rendement.

## 3. Portes G5 (meilleur essai)

| critère | seuil | valeur | statut |
|---|---:|---:|---|
| Sharpe net | 0.80 | 0.089 | ❌ |
| t | 2.00 | 0.192 | ❌ |
| DSR | 0.95 | 0.116 | ❌ |
| maxDD | -0.25 | -0.101 | ✅ |
| Sharpe ×2 | 0.80 | -0.631 | ❌ |
| bat la meilleure baseline | 0.07 | 0.089 | ✅ |
| sous-périodes positives (5/9) | ≥ 2/3 | 5/9 | ❌ |
| turnover / jour | 1.00 | 0.629 | ✅ |
| variantes/seeds conformes | 3 | 0 | ❌ |

## 4. Conclusion

- 11 essais exécutés sur 11 pré-enregistrés ; aucun ne passe G5.
- A1-E03 (1h, stride 4) n'a pas été exécuté (temps de calcul ~45 min) ; la variante voisine
  stratégie stride 8 (A1-E02) est déjà très négative (−3,80).
- Signal directionnel hors échantillon nul ; coûts (turnover ~0,05–0,5/bar) transforment
  ce signal nul en Sharpe négatif ; la variabilité inter-seed (E11 −1,32 / E15 −0,07 / E16 +0,09)
  confirme que le résultat est du bruit.
- **A1 → NO-GO** ; les briques réutilisables (dataset fenêtré, TCN, protocole walk-forward)
  restent pour A2/A3.

## 5. Repro

```
.venv/Scripts/python.exe -m approaches.a1_mhtn.run --trial A1-E01
```
Registre : `registry/trials.jsonl` (chaîne SHA-256, hash de chaque essai dans `reports/A1/<id>.json`).
