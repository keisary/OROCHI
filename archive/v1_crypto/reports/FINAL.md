> **MISE À JOUR 2026-12-23 — v2 deep + hold-out A2-E38 (verdict final)**

Après la v0 (0/9 GO), la v2 a produit un **candidat GO** : **A2-E38** (carry funding, fenêtre 7 j,
lag 0, quintiles 30 %, âge ≥ 90 j, inv-vol, convention f_{t+1}) — dev : Sharpe 1.892, t 4.52,
DSR(40) 0.991, DSR(n=114) 0.976, maxDD 0.194, ×2 1.523 ; review indépendant GO concordant.

**Hold-out ouvert UNE fois** (protocole `docs/HOLDOUT-A2.md`, commit `b8d68e8` avant exécution ;
`reports/A2-HOLDOUT.json`) — période 2026-06-01 → 2026-12-20 (203 jours) :

| | Sharpe net | t | maxDD | total | ×2 |
|---|---|---|---|---|---|
| **A2-E38 (hold-out)** | **0.15** | 0.11 | 0.078 | **+0.62 %** | -0.29 |
| tsmom_30 même période | 1.66 | 1.24 | 0.154 | +40.3 % | — |

→ **CANDIDAT NON CONFIRMÉ** : le edge carry de la période dev ne s'est pas reproduit sur le
hold-out (Sharpe 0.15, +0.6 % en 7 mois, sous tsmom_30 à 1.66). **OROCHI v1 : aucun système
déployable.** Hold-out consommé (règle : une seule ouverture).

Autres résultats v2 : composite SYS-E32 (1.584, DSR cum 0.909 → NO-GO littéral), A1 deep NO-GO
(0.622), A4 deep NO-GO (pas de nouvel essai), A6 deep interrompu (CHECKPOINT). n_trials cumulé : 115.

---

# OROCHI — rapport final (2026-12-23)

## Verdict global

**0 / 9 approches survivent aux seuils pré-enregistrés → aucun GO.**
**Le hold-out 2026-06-01 → 2026-12-21 n'a jamais été ouvert** (règle : il ne s'ouvre que
pour un survivant ; l'ouvrir sans survivant serait du data snooping).
`n_trials` total consigné : **47** (chaîne agrégée `registry/trials.jsonl`, valide).

## Tableau récapitulatif (OOS dev 2085–2086 j, 2020-09-14 → 2026-05-31, net de coûts)

| Approche | Meilleur essai | Sharpe OOS | t | DSR | maxDD | Sharpe ×2 | turnover | n_trials | verdict |
|---|---|---|---|---|---|---|---|---|---|
| A1 Le Classeur (LGBM/MLP cross-section) | E03 | 0.992 | 2.37 | 0.912 | 0.519 | 0.468 | 1.099 | 4 | NO-GO |
| A2 Le Porteur (carry funding) | E08 | **1.068** | **2.55** | 0.788 | 0.521 | 0.860 | 0.272 | 14 | NO-GO |
| A3 Le Trend (LSTM Sharpe diff.) | E01 | 0.548 | 1.31 | 0.788 | 0.453 | 0.073 | 0.540 | 2 | NO-GO |
| A4 Le Filtre (méta-labeling triple-barrière) | E01 | 0.996 | 2.38 | **0.974** | 0.725 | 0.781 | 0.598 | 2 | NO-GO |
| A5 Le Monde (GAN/diffusion → bootstrap) | E03 | 0.068 | 0.16 | 0.131 | 0.818 | −0.533 | 1.136 | 6 | NO-GO |
| A6 Le Joueur (PPO profond) | E01 | 0.798 | 1.91 | 0.918 | 0.612 | 0.262 | 0.632 | 2 | NO-GO |
| A7 Le Réseau (GNN cross-asset) | E01 | −0.600 | −1.43 | 0.002 | 0.924 | −0.852 | 0.517 | 4 | NO-GO |
| A8 L'Œil (order-flow 5 m) | E04 | 0.166 | 0.23 | 0.099 | 0.183 | −0.108 | 0.234 | 9 | NO-GO |
| A9 Le Lecteur (sentiment FNG) | E01 | 0.443 | 1.06 | 0.503 | 0.830 | 0.432 | 0.030 | 4 | NO-GO |

Références S0 dev (même OOS, top-50 liquide, n_trials=6) : `tsmom_30` **0.741 / t 1.77**,
`carry_7` 0.248, `equal_weight` 0.308, `reversal_5` −0.159, `random_5_5` −0.239.
Seuils de survie (COMMON.md) : Sharpe ≥ 0.8 ; t ≥ 2 ; DSR ≥ 0.95 ; maxDD < 0.25 ;
Sharpe ×2 ≥ 0.8 ; bat tsmom_30 et random.

## Ce que les chiffres disent

- **4 approches battent la baseline** `tsmom_30` (0.741) en Sharpe OOS net : A2 1.068,
  A4 0.996, A1 0.992, A6 0.798 (juste sous 0.8). Le signal existe, mais aucun ne passe
  l'ensemble des portes.
- **Le tueur n°1 = maxDD** : 0.45–0.73 chez les quatre meilleures (seuil < 0.25).
  A4 passe le DSR (0.974) mais son book concentré (4,8 noms/jour) triple le turnover
  et culmine à −73 %.
- **Le tueur n°2 = les coûts** (stress ×2) : A1 0.992 → 0.468, A6 0.798 → 0.262,
  A4 0.996 → 0.781. Seul A2 tient ×2 (0.860) mais échoue DSR (0.788 avec n=14) et DD (0.52).
- **Le carry brut n'est pas un edge sur l'univers liquide** : sans filtre de liquidité
  il affichait Sharpe 1.7, dominé par des micro-caps (DEXEUSDT ±80 %/j) ; sur le top-50
  il tombe à 0.25 (S0) et le meilleur raffinement A2-E08 atteint 1.068 mais fragile
  (Sharpe 2025 négatif, convention de funding f_{t+1} → 0.93).
- **Les modèles lourds n'ont rien apporté** : GNN A7 (−0.60) ≤ MLP apparié (−0.55) ;
  LSTM A3 0.548 ≤ baseline ; order-flow 5 m A8 0.166 ; sentiment A9 0.443 (FNG seul) ;
  monde synthétique A5 dégrade (0.068 < 0.158) — DDPM ne passe pas le TSTR, bootstrap retenu.
- **A6 (PPO) est le plus proche d'un seuil** : 0.798 / t 1.91 / DSR 0.918 — mais DD 0.61
  et ×2 0.26.

## Pourquoi le hold-out n'est pas ouvert

Règle pré-enregistrée : hold-out ouvert **une seule fois**, uniquement pour un survivant.
0/9 survivant → ouvrir le hold-out serait du data snooping. Il reste **intact**
(2026-06-01 → 2026-12-21, 204 jours) et disponible pour une v2, avec `n_trials = 47`
à reporter dans le DSR.

## Pistes v2 (ce qui attaque les tueurs identifiés)

1. **Contrôle du risque** : vol targeting, cap de drawdown, plafond de concentration —
   c'est le levier direct sur maxDD (0.52–0.73 → cible < 0.25).
2. **Baisser le turnover** : rebalance plus lente, seuils de no-trade, pénalité explicite
   in-sample — levier direct sur ×2 coûts.
3. **Combiner** : A2 (carry) + A4/A1 (filtre/ranking) sur un book commun, A6 avec
   contrainte d'exposition.
4. **Puissance statistique** : plus de seeds/folds, n_trials mieux maîtrisé (A2 n=14 →
   DSR 0.788 ; A1 n=4 → 0.912).

## Chaîne de preuve / repro

- Registre : `registry/trials.jsonl` (47 essais, chaîne SHA-256 valide),
  `registry/TRIALS_SUMMARY.md`.
- Références : `reports/S0-baselines.md` / `.json` (dev-only, 2086 j).
- Par approche : `reports/AN.json`, `approaches/aN/REPORT.md`, `REVIEW.md`, `trials.jsonl`,
  `tests/` (verts : A1 15, A2 20, A3 13, A4 15, A5 24, A6 8, A7 21, A8 17, A9 18) ;
  socle : 46 tests.
- Merges sur `main` : A3 `1ae47a2`, A2 `d93dc97`, A1 `76dac91`, A7 `8a4efc8`, A8 `7c3a891`,
  A9 `55848b8`, A4 `4a26776`, A5 `98ee808`, A6 `e1e0546`.
- Repro par approche : voir `REPORT.md` de chacune (`run.py` rejouable, seeds fixées).

## Incident de session (traçabilité)

Les crédits du provider ont été épuisés à 03:01 UTC le 22/12 (`HTTP 403 Insufficient
balance`) : les reviewers subagents A4/A5/A6 n'ont pas pu tourner. REVIEW.md de A4 (écrit
avant la coupure) et A5/A6 ont été produits par l'orchestrateur ; A6 a été terminé par
l'orchestrateur (tests, run.py, pré-enregistrement, run complet 80 min CUDA, rapport).
Aucun chiffre OOS n'a servi à choisir un paramètre.

## Suite v3/v4 (2026-12-23) — Dukascopy daily puis intraday 1h : NO-GO

- **Dukascopy daily** (23 essais, cumul 139 ; holdout 2019-2026 intact) : NO-GO. Univers low-cost réduit à
  48 instruments (36 FX, 9 indices, XAU/LIGHT/BRENT) ; baseline TSMOM 12 m E01 −0,115 ; candidat a priori E03 −0,482 ;
  meilleur cas E23 0,338 (trend lent non-FX, 12 instruments, DD 6,8 %). Sur 2003-2018 le trend est ~0 brut, les
  coûts font le reste ; données Dukascopy corrompues sur quelques séries (nettoyage documenté).
- **Dukascopy intraday 1h** (23 essais, cumul 162 ; holdout 2021-2026 intact) : NO-GO. L'overnight drift des indices
  existe brut (6–19 %/an, Sharpe 0,43–0,92 — la littérature est confirmée) mais 2 jambes/jour coûtent 6,2–21,6 %/an
  au spread proxy → E05 net −0,037 (brut 0,455) ; meilleur non-baseline E09 0,176 (overnight + filtre SMA200) ;
  la meilleure « stratégie » nette est le buy&hold USA500 (0,536). Bugs attrapés avant tout chiffre retenu :
  look-ahead barre 23:00, moteur close-to-close ratant le gap d'ouverture.
- **État final** : **162 essais pré-enregistrés, 12 approches/chantiers, 0 survivant**. Hold-outs : crypto consommé
  (échec A2-E38), Dukascopy daily 2019-2026 et Dukascopy 1h 2021-2026 **intacts** (jamais ouverts).
- **Conclusion** : aucun edge robuste après coûts n'a été trouvé sur les données et méthodes essayées à ce jour.
