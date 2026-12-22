# A1 — Le Classeur : rapport d'évaluation

**Verdict : NO-GO** — `n_trials = 4` (essais pré-enregistrés dans `trials.jsonl`, chaîne
SHA-256 valide). Meilleur essai pré-enregistré : **A1-E03 (MLP h=7, déciles)** —
Sharpe net OOS **0.992**, t **2.37**, DSR **0.912**, maxDD **0.519**, Sharpe ×2 **0.468**.
L'essai primaire **A1-E01 (LightGBM h=1, déciles)** échoue : Sharpe 0.744, t 1.78,
DSR 0.764, maxDD 0.749, ×2 0.274.

## Hypothèse (H1, pré-enregistrée)

Un modèle non linéaire (LightGBM puis MLP) entraîné sur momentum + volatilité + volume +
funding + âge + beta BTC prédit le rang cross-sectionnel du rendement futur des perps et
bat les baselines (tsmom_30 : Sharpe 0.741, t 1.77 ; S0 dev 2019-09-08 → 2026-05-31)
en OOS net de coûts.

## Protocole

- **Données** : `crypto_1d` + `funding_1d` via `PanelStore("D:/OROCHI/data")`, barre
  incomplète 2026-12-22 exclue, **tronqué à 2026-05-31** (hold-out 2026-06-01 →
  2026-12-21 jamais lu ni évalué). 2458 dates, 402 447 lignes.
- **Univers** : top 50 par `quote_volume` médian rolling 30 j, historique ≥ 30 j,
  règle `tools/run_baselines.py` reproduite ; 44.3 noms éligibles/jour en moyenne.
- **Features (20, causales)** : `ret_1/3/7/14/30/60/90`, `vol_7`, `vol_30`, `range`,
  `log_qv`, `qv_z30`, `taker_buy_ratio`, `log_trades`, `fund_mean_7`, `fund_mean_30`,
  `fund_z_7`, `fund_prev` (J-1), `age`, `beta_btc` (rolling 30). Aucune feature n'utilise
  de donnée > t (test de perturbation du futur + test de décalage d'1 bar).
- **Label** : `fwd_ret_h`, h ∈ {1, 7}, rang pct cross-sectionnel par date parmi l'univers
  éligible (0..1). Embargo 7 ≥ h.
- **Walk-forward purgé** : train 365 / test 90 / embargo 7 (`purged_splits`), 24 folds,
  OOS = union des fenêtres test = **2086 jours** (2020-09-14 → 2026-05-31). Poids nuls
  hors fenêtres test (pas de position pendant l'embargo).
- **Modèles** : LightGBM (300 arbres, lr 0.03, leaves 15, min_child 100, subsample/
  colsample 0.8, λ=1, seed 42) ; MLP sklearn (64,32), imputation médiane + standardisation
  ajustées sur le train. Hyperparamètres fixés avant le run, aucun tuning.
- **Poids** : long top décile / short bottom décile (k = floor(0.1·n) ≈ 4 par jambe,
  ±0.5/k, |w|=1, somme = 0) ; variante w ∝ score démeané par date.
- **Coûts** : taker 5 bps + slippage 1 bp sur le turnover (`CostModel`), funding
  journalier facturé aux poids, stress ×1.5 / ×2. Métriques `summarize_metrics` du socle,
  DSR avec `n_trials = 4`.

## Résultats OOS (net, 2086 jours, 2020-09-14 → 2026-05-31)

| essai | modèle | h | poids | Sharpe | t | DSR | maxDD | turnover | Sharpe ×2 |
|---|---|---|---|---|---|---|---|---|---|
| A1-E01 (primaire) | LightGBM | 1 | déciles | 0.744 | 1.78 | 0.764 | 0.749 | 1.07 | 0.274 |
| A1-E02 | LightGBM | 7 | déciles | 0.122 | 0.29 | 0.224 | 0.847 | 0.68 | −0.171 |
| A1-E03 | MLP | 7 | déciles | **0.992** | **2.37** | **0.912** | 0.519 | 1.10 | 0.468 |
| A1-E04 | LightGBM | 7 | ∝ score | 0.324 | 0.78 | 0.393 | 0.604 | 0.46 | 0.024 |

Seuils COMMON : Sharpe ≥ 0.8, t ≥ 2, DSR ≥ 0.95, maxDD < 0.25, Sharpe ×2 ≥ 0.8,
bat tsmom_30 (0.741 / t 1.77 ; S0 dev) et random_5_5 (−0.239 ; S0 dev).

| seuil | A1-E03 (meilleur) | A1-E01 (primaire) |
|---|---|---|
| Sharpe ≥ 0.8 | OK (0.992) | NON (0.744) |
| t ≥ 2 | OK (2.37) | NON (1.78) |
| DSR ≥ 0.95 | **NON (0.912)** | NON (0.764) |
| maxDD < 0.25 | **NON (0.519)** | NON (0.749) |
| Sharpe ×2 ≥ 0.8 | **NON (0.468)** | NON (0.274) |
| bat tsmom_30 (0.741 / t 1.77) | OK | OK marginal (0.744 / 1.78) |
| bat random_5_5 (−0.239) | OK | OK |

→ **NO-GO** : 3 seuils non satisfaits par le meilleur essai (E03 : DSR, maxDD, ×2),
5 par l'essai primaire (E01 : Sharpe, t, DSR, maxDD, ×2 ; bat tsmom_30 de justesse).

### Décomposition diagnostique (même config, pas un essai supplémentaire)

| | A1-E01 | A1-E03 |
|---|---|---|
| Sharpe brut (0 coût, 0 funding) | 1.803 (t 4.31) | 1.668 (t 3.99) |
| rendement brut | 24.7 bps/j | 21.1 bps/j |
| frais (turnover × 6 bps) | −6.45 bps/j | −6.59 bps/j |
| funding | −8.04 bps/j | −2.01 bps/j |
| rendement net | 10.2 bps/j | 12.5 bps/j |
| maxDD brut / net | 0.500 / 0.749 | 0.369 / 0.519 |

Le signal brut existe (Sharpe 1.7–1.8, t ≈ 4) mais il est mangé à ~40–60 % par les frais
(turnover ≈ 1.1/jour) et le funding ; et même brut, le drawdown dépasse 0.25.

## Verdict

**NO-GO.** Aucun essai pré-enregistré ne passe tous les seuils COMMON. Le primaire
LightGBM h=1 échoue sur 5 seuils (Sharpe 0.744, t 1.78, DSR 0.764, maxDD 0.749, ×2 0.274 ;
il ne bat tsmom_30 que de justesse, 0.744 > 0.741 et 1.78 > 1.77) ; le meilleur essai
(MLP h=7) échoue sur DSR (0.912),
maxDD (0.519) et résistance aux coûts ×2 (0.468). Par cohérence avec la règle
« GO si et seulement si TOUS les seuils passent », l'approche est rejetée. Le hold-out
2026-06-01 → 2026-12-21 n'a pas été utilisé et ne doit pas être ouvert pour sauver
cette approche.

## 3 raisons de ne pas croire

1. **Sélection parmi 4 essais et primaire raté.** Le seul Sharpe ≥ 0.8 (0.992) est un
   essai secondaire (MLP h=7) ; le primaire LightGBM h=1 plafonne à 0.744 (t 1.78). Avec
   n_trials = 4 le DSR retombe à 0.912 < 0.95 : l'effet a une bonne probabilité d'être
   en partie un artefact de recherche. Le MLP n'a d'ailleurs pas convergé en 150
   itérations (ConvergenceWarning sur la majorité des folds) : ses pesos sont instables.
2. **Économie fragile : 41–59 % du brut part en frais + funding.** Turnover 1.1/jour sur des
   déciles de 4–5 noms, soit 6.5 bps/jour de frais (≈24 %/an) et jusqu'à 8 bps/jour de
   funding pour E01. Le Sharpe ×2 tombe à 0.47 (E03) et 0.27 (E01). Le résultat net
   suppose 5 bps taker + 1 bp slippage exacts et un funding capté au fixing ; avec des
   déciles concentrés sur des alts du top 50, le slippage réel et l'impact sont
   probablement supérieurs, et la capacité est faible.
3. **Drawdown structurel et inférence optimiste.** Même sans coût, le maxDD est de 0.50
   (E01) et 0.37 (E03), très au-delà du seuil 0.25 : risque de queue extrême (crypto
   2020-2026), beta résiduel et exposition au retournement de funding. De plus les labels
   h=7 se chevauchent (7 jours de recouvrement entre dates d'entraînement et entre
   prédictions quotidiennes), ce qui autocorrèle les rendements OOS et rend les t-stats
   et le Sharpe plus favorables que sous hypothèse iid ; l'évaluation ne corrige pas
   cette corrélation sérielle (le DSR ne corrige que le nombre d'essais).

## Traçabilité

- Essais : `approaches/a1_classeur/trials.jsonl` (4 entrées, chaîne valide).
- Chiffres : `reports/A1.json` ; par essai : `approaches/a1_classeur/results.json` ;
  attribution coûts/funding : `approaches/a1_classeur/diagnostics.json` (`diagnose.py`).
- Code : `src/features.py`, `src/portfolio.py`, `src/model.py`, `src/pipeline.py`,
  `run.py` ; 15 tests (`tests/`) dont perturbation du futur et décalage d'1 bar.
