# OROCHI — Roadmap de travail (v2 · FX intraday 1h/4h)

Mise à jour : 2026-12-23 · dépôt `D:/OROCHI` — **branche `main` seule** (branches v1 supprimées),
ancien projet crypto archivé dans `archive/v1_crypto/`.

**But** : un système de trading systématique **IA** sur 25 instruments FX+métaux, TF **1h & 4h**,
horizon **1 h → 48 h**, net de coûts, validé sur un **hold-out unique** (2022-01-01 → 2026-12-18).

---

## Vue d'ensemble

| # | Phase | Contenu | Livrable | Gate | Statut |
|---|---|---|---|---|---|
| **M0** | Nettoyage & refonte | branches v1 supprimées ; archive v1 ; docs v2 | `README.md`, `docs/` | — | ✅ fait |
| **M1** | Données | télécharger 1h ask + 4h bid/ask (25 instr.) ; QA | `data/panels/fx_1h.parquet`, `fx_4h.parquet`, `reports/DATA_QUALITY.md` | **G1** | ✅ fait (2026-12-23) |
| **M2** | Features | ~110 features causales (6 familles + multi-échelle) | `features/`, `docs/FEATURES.md`, `tests/` | **G2** | ✅ fait (2026-12-23) |
| **M3** | Labels | L1 / L3 / L5 pour les 8 couples (TF, h) | `labels/`, `tests/` | **G3** | ✅ fait (2026-12-23) |
| **M4** | Juge & baselines | backtest, coûts, walk-forward purgé, métriques, registre, S0 | `socle/`, `reports/S0-baselines.md` | **G4** | ✅ fait (2026-12-23) |
| **M5** | **A1 — MHTN** (pilote) | TCN multi-horizons + têtes L1/L3/L5 | `approaches/a1_mhtn/`, `reports/A1-MHTN.json` | **G5** | ✅ fait — **NO-GO** (2026-12-24) |
| **M6** | **A2 — CGAT** | GAT biparti devises ↔ paires | `approaches/a2_cgat/`, `reports/A2-CGAT.json` | **G6** | ✅ fait — **NO-GO** (2026-12-24) |
| **M7** | **A3 — PPO-PF** | PPO portefeuille, exécution open_{t+1} | `approaches/a3_ppo_pf/`, `reports/A3-PPO-PF.json` | **G7** | ✅ fait — **NO-GO** (2026-12-24) |
| **M8** | Hold-out (unique) | ouverture unique pour un survivant | `reports/HOLDOUT.json`, `reports/FINAL.md` | **G8** | ⏭️ prochain |

---

## Les portes (gates) — critère de sortie de chaque phase

**G1 — Données**
- 25 instruments présents (23 paires + XAUUSD + XAGUSD) ;
- ≥ 99 % des barres attendues par instrument sur DEV (2015-01-01 → 2021-12-31 pour 1h **et** 4h ; métaux ≥ 94 %) ;
- aucune barre à spread ≤ 0 ou NaN critique après nettoyage ; trous documentés ;
- `max(ts)` du panneau DEV = 2021-12-31 (hold-out physiquement absent des fichiers d'approche).

**G2 — Features**
- test de perturbation du futur : Δ = 0 exactement pour toutes les features ;
- 25 instruments × toutes les features calculées ; NaN de warm-up gérés (30 j) ;
- `docs/FEATURES.md` (nom, formule, fenêtre, causalité) ; ≥ 20 tests ; calcul < 5 min.

**G3 — Labels**
- label à t+h = mid_{t+h}/mid_t − 1 exact sur données jouet ; L3 (triple-barrière) vérifié au cas près ;
- purge/embargo = h (+1) vérifiés : aucune ligne train dont le label chevauche le test ;
- distribution des labels documentée (classes L3, sous-échantillonnage 1/h).

**G4 — Juge & baselines**
- tests verts ; net = gross − frais(turnover) − (0 funding) calculé à la main vérifié ;
- walk-forward purgé (train 2 ans / valid 3 mois / test 6 mois / embargo h) — folds chronologiques ;
- baselines S0 calculés sur DEV : **TSMOM_5j, TSMOM_20j, random_weights, equal-weight long** ;
- registre `trials.jsonl` : chaîne SHA-256 valide ; `n_trials` part de 0 pour OROCHI v2.

**G5 / G6 / G7 — Approches (une par phase)**
Un essai **pré-enregistré** passe **tous** les seuils d'`OBJECTIVE.md` :
Sharpe net ≥ 0,80 · t ≥ 2,0 · DSR ≥ 0,95 · maxDD < 25 % · Sharpe ×2 ≥ 0,80 · bat les baselines ·
≥ 3 variantes/seeds conformes · ≥ 2/3 sous-périodes positives · turnover ≤ 1,0/j · reproductible ·
`REVIEW.md` concordant (0 bloquant).
**Sinon** : ≤ 20 essais pré-enregistrés ou 4 jours (A1/A2) / 5 jours (A3) → NO-GO documenté, phase suivante.

**G8 — Hold-out**
Ouvert **une seule fois**, pour un candidat unique, protocole commité avant exécution :
CONFIRMÉ si Sharpe > 0 et rendement total > 0 · FORT si Sharpe ≥ 0,8 · ÉCHEC sinon.
Aucun candidat → hold-out jamais ouvert → bilan NO-GO final.

---

## Séquencement et charge

| Phase | Durée (j-personne) |
|---|---|
| M1 Données | 1 |
| M2 Features | 2 |
| M3 Labels | 0,5 |
| M4 Juge & baselines | 1 |
| M5 A1 MHTN | 3–4 |
| M6 A2 CGAT | 3–4 |
| M7 A3 PPO-PF | 4–5 |
| M8 Hold-out | 0,5 |
| **Total** | **~15–18** |

---

## Ce qui est en cours / prochaine action

- ✅ **M1** fait (2026-12-23) : 1h ask + 4h bid/ask téléchargés (25 instruments), panneaux `fx_1h` (1 856 977 lignes) et `fx_4h` (481 699 lignes, 2015→), `reports/DATA_QUALITY.md` : **G1 PASS** (paires ≥ 99 %, métaux 94,7–95,0 %, 0 spread ≤ 0, 0 doublon) ; 12 tests verts.
- ✅ **M2** fait (2026-12-23) : `features/fx_features.py` — **96 features 1h / 100 features 4h** (6 familles), `docs/FEATURES.md`, 23 tests dont perturbation du futur (Δ = 0 exact) ; calcul 40 s (1h) + 10 s (4h) ; 35 tests verts ; **G2 PASS**.
- ✅ **M3** fait (2026-12-23) : `labels/fx_labels.py` — 16 colonnes par TF (L1, L1cs, L3, L5 × 4 horizons) ; `data/labels/fx_{1h,4h}_labels.parquet` (11,2 s + 2,6 s) ; `docs/LABELS.md` ; 16 tests dont L3 vérifié cas par cas et purge/embargo ; 51 tests verts ; **G3 PASS**.
- ✅ **M4** fait (2026-12-23) : `socle/` (engine, costs, metrics DSR, walkforward purgé 9 folds, registre SHA-256) ; `tools/run_baselines.py` → `reports/S0-baselines.md|json` ; 24 tests socle ; 77 tests verts ; **G4 PASS**.
- ✅ **M5** fait (2026-12-24) : `approaches/a1_mhtn/` (dataset fenêtré, TCN causal MHTN, entraînement, évaluation walk-forward 9 folds, 12 essais pré-enregistrés) ; `.venv` torch CPU ; 11 essais exécutés (E03 non lancé) — meilleur Sharpe 0,09 (E16), DSR ≤ 0,12, aucun conforme → **G5 FAIL, A1 NO-GO** ; diagnostic fold 0 : corr(pred L1, vrai) ≈ 0, L3 = classe majoritaire ; rapport `approaches/a1_mhtn/REPORT.md`.
- ✅ **M6** fait (2026-12-24) : `approaches/a2_cgat/` — graphe biparti 25 instruments ↔ 11 devises (GAT dense 2 couches, 12 essais pré-enregistrés, 12 exécutés) ; meilleur Sharpe 0,36 (E11), DSR ≤ 0,14 → **G6 FAIL, A2 NO-GO** ; rapport `approaches/a2_cgat/REPORT.md`.
- ✅ **M7** fait (2026-12-24) : `approaches/a3_ppo_pf/` — PPO portefeuille (exécution open_{t+1}, 12 essais pré-enregistrés, 12 exécutés) ; meilleur Sharpe −0,02 (E15), DSR ≤ 0,02 → **G7 FAIL, A3 PPO-PF NO-GO** ; rapport `approaches/a3_ppo_pf/REPORT.md`.
- ➡️ **Prochaine action : M8 — bilan final** (aucun candidat → hold-out jamais ouvert → `reports/FINAL.md`).

## Règles invariantes (rappel)

- Pas de code avant validation de l'étape par l'orchestrateur ; chaque essai **pré-enregistré** avant
  évaluation ; registre SHA-256 ; hold-out jamais lu par les builders ; seul l'orchestrateur écrit sur
  `main`, merge après tests verts + rejeu identique + revue indépendante.
- Détail des conventions : `docs/CONVENTIONS.md` — critères : `docs/OBJECTIVE.md`.
