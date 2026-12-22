# A4 — Le Filtre (méta-labeling triple-barrière sur tsmom_30) — Rapport

**Verdict : NO-GO** — n_trials = 2.

## Hypothèse (H1)
Filtrer les signaux `tsmom_30` par la probabilité de succès apprise par méta-labeling
triple-barrière (p > seuil, taille ∝ p − seuil) augmente le Sharpe net OOS par rapport
à `tsmom_30` brut.

## Protocole (pré-enregistré, `trials.jsonl`)
- **Données** : `PanelStore("D:/OROCHI/data")`, `crypto_1d` + `funding_1d`, barre en
  cours 2026-12-22 exclue, **panel tronqué à 2026-05-31** (hold-out 2026-06-01 →
  2026-12-21 non utilisé). 2458 dates (2019-09-08 → 2026-05-31).
- **Univers** : top 50 par volume quote médian 30 j, historique ≥ 30 j (règle S0).
- **Signal primaire** : `tsmom_30` = sign(close/close.shift(30) − 1), côté par
  (date, symbole).
- **Label triple-barrière** : H = 14 j ; σ = vol réalisée 20 j × √14 ;
  k = 1.5 ; entrée close[t] ; chemin high/low t+1…t+14 ; label 1 si la barrière
  favorable (+kσ long / −kσ short) est touchée d'abord, 0 sinon ; deux barrières
  dans la même barre → 0 (conservateur). Taux de positifs : 18.9 %.
- **Features** (11, causales) : side, vol_20, ret_5, ret_30, funding_z (funding 7 j
  z cross-sectionnel), taker_ratio, dist_sma20, age, z_qvol30, dispersion, beta_btc.
- **Modèle** : LGBMClassifier(200 arbres, lr 0.05, 15 feuilles, min_child 100,
  subsample 0.8, colsample 0.8, reg_lambda 5, seed 42), ré-entraîné par fold.
- **Walk-forward purgé** : train 365 / test 90 / embargo 7 (24 folds) ; OOS =
  union des fenêtres test = 2086 jours (2020-09-14 → 2026-05-31). Les signaux
  d'entraînement dont le label dépasse `test_start` (t+14 ≥ test_start) sont purgés
  (plus strict que l'embargo 7 j).
- **Poids** : p > seuil ; poids brut = side × (p − seuil) ; renormalisation |w| = 1
  chaque jour ; 0 les jours sans sélection.
- **Coûts** : taker 5 bps + slippage 1 bp sur le turnover ; funding journalier ;
  stress coûts ×2 ; métriques `socle.backtest.metrics.summarize_metrics`.
- **Essais** : A4-E01 seuil 0.55 ; A4-E02 seuil 0.60 (n_trials = 2, chaîne vérifiée).

## Chiffres OOS (dev ≤ 2026-05-31)

| Essai | seuil | Sharpe | t | DSR | maxDD | Sharpe ×2 | turnover | total ret | signaux | jours investis |
|---|---|---|---|---|---|---|---|---|---|---|
| A4-E01 | 0.55 | **0.996** | **2.38** | **0.974** | 0.725 | 0.781 | 0.598 | +1038 % | 5496 | 54.4 % |
| A4-E02 | 0.60 | 0.943 | 2.25 | 0.962 | 0.639 | 0.739 | 0.498 | +698 % | 3841 | 44.1 % |

Référence calculée sur la même fenêtre dev (même univers, mêmes coûts, mêmes splits) :
`tsmom_30` brut → Sharpe **0.741**, t **1.77**, DSR 0.893, maxDD 0.491, ×2 0.676,
turnover 0.182.

### Portes de survie (COMMON.md) — meilleur essai A4-E01
| Critère | Seuil | Valeur | Statut |
|---|---|---|---|
| Sharpe net OOS | ≥ 0.80 | 0.996 | ✔ |
| t-stat | ≥ 2.00 | 2.38 | ✔ |
| DSR (n_trials=2) | ≥ 0.95 | 0.974 | ✔ |
| maxDD | < 0.25 | 0.725 | ✘ |
| Sharpe à coûts ×2 | ≥ 0.80 | 0.781 | ✘ |
| Bat tsmom_30 (Sharpe) | > 0.80 | 0.996 (> 0.741 dev) | ✔ |
| Bat tsmom_30 (t) | > 2.00 | 2.38 (> 1.77 dev) | ✔ |

A4-E02 échoue aux deux mêmes portes (maxDD 0.639, ×2 0.739).
**GO si et seulement si toutes les portes passent → NO-GO.**

## Lecture
Le filtre méta améliore bien la précision : sur l'OOS labellisé, le taux de succès
des signaux retenus est 29.2 % (seuil 0.55) / 29.9 % (0.60) contre 18.8 % pour tous
les signaux `tsmom_30` ; AUC OOS de p(win) = 0.623. Le Sharpe net passe de 0.741
(tsmom_30 dev) à 0.996. Mais le sizing continu et la sélection réduisent l'exposition
à ~4.8 noms/jour sur 54 % des jours, ce qui gonfle le turnover (0.598/j vs 0.182)
et le drawdown (0.725 vs 0.491). Le gain de Sharpe ne survit pas aux coûts ×2
(0.781) et le maxDD reste très au-dessus de 0.25.

## 3 raisons de ne pas croire
1. **Le maxDD explose (0.725 vs 0.491 pour tsmom_30)** : le filtre concentre le
   book (~4.8 noms/jour, 45 % des jours à plat) ; le Sharpe plus élevé s'accompagne
   d'une queue gauche bien plus épaisse, et la porte maxDD < 0.25 est très loin.
2. **L'edge est marginal face aux coûts** : turnover 0.598/jour (3.3× tsmom_30) ;
   à coûts ×2 le Sharpe tombe à 0.781 < 0.8. Toute hausse de frais, de slippage ou
   de capacité efface l'amélioration.
3. **Gain fragile et non confirmé hors échantillon** : 2 seuils essayés, AUC modeste
   (0.623), labels conservateurs (18.9 % de positifs, même-barre = échec), 54 % de
   jours investis seulement — le surcroît de Sharpe peut venir de quelques épisodes
   favorables ; le hold-out 2026-06-01 → 2026-12-21 n'a pas été vu et doit trancher.

## Repro
- `"$PY" -m pytest approaches/a4_filtre/tests -q` → 15 tests verts.
- `"$PY" -m approaches.a4_filtre.run --out reports/A4.json` → `reports/A4.json`.
- Aucune écriture hors `approaches/a4_filtre/**` et `reports/A4.*`.
