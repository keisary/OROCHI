# STATUS — OROCHI FX intraday (v2)

| phase | état | commit / note |
|---|---|---|
| M0 — Nettoyage & refonte | ✅ fait (2026-12-23) | branches v1 supprimées ; `archive/v1_crypto/` ; docs v2 |
| M1 — Données | ✅ fait (2026-12-23) | `fx_1h` 1 856 977 l. · `fx_4h` 481 699 l. (2015→) ; `reports/DATA_QUALITY.md` G1 PASS ; 12 tests verts |
| M2 — Features | ✅ fait (2026-12-23) | `features/fx_features.py` : 96 (1h) / 100 (4h) features ; `docs/FEATURES.md` ; 23 tests ; G2 PASS |
| M3 — Labels | ✅ fait (2026-12-23) | `labels/fx_labels.py` : 16 cols (L1/L1cs/L3/L5) × 1h/4h ; 16 tests ; G3 PASS |
| M4 — Juge & baselines | ✅ fait (2026-12-23) | `socle/` (5 modules) + `tools/run_baselines.py` + S0 ; 24 tests ; G4 PASS |
| M5 — A1 MHTN | ✅ fait — **NO-GO** (2026-12-24) | TCN multi-horizons + têtes L1/L3/L5 ; 11 essais exécutés / 12 pré-enregistrés ; meilleur Sharpe 0,09 (seuil 0,80) ; G5 FAIL |
| M6 — A2 CGAT | ✅ fait — **NO-GO** (2026-12-24) | GAT biparti devises ↔ paires ; 12 essais exécutés / 12 pré-enregistrés ; meilleur Sharpe 0,36 (E11) ; G6 FAIL |
| M7 — A3 PPO-PF | ✅ fait — **NO-GO** (2026-12-24) | PPO portefeuille, exécution open_{t+1} ; 12 essais exécutés / 12 pré-enregistrés ; meilleur Sharpe −0,02 (E15) ; G7 FAIL |
| M8 — Bilan final | ⏭️ **prochaine** | aucun candidat → hold-out jamais ouvert → `reports/FINAL.md` |

## Données présentes dans `data/` (hors git)
- **v2** : `panels/fx_1h.parquet` (1 856 977 l.), `panels/fx_4h.parquet` (481 699 l.) ;
  `features/fx_{1h,4h}_features.parquet` ; `labels/fx_{1h,4h}_labels.parquet`
- (v1, archive) : `panels/crypto_1d.parquet`, `funding_1d.parquet`, `panels/duka_1d.parquet`,
  `panels/duka_1h.parquet`, `_raw_binance/`, `intraday_a8/`, `paper/`

## Journal
- 2026-12-23 — M0 : suppression des 16 branches v1 (il reste `main`), réorganisation
  `archive/v1_crypto/`, création `docs/{ROADMAP,OBJECTIVE,CONVENTIONS,STATUS}.md`,
  README v2. Prochaine étape : M1.

- 2026-12-23 — M1 : téléchargé 1h ask + 4h bid/ask (25 instr.) via `D:/SKULD/scripts/download_data.py` ; panneaux mid construits (`tools/build_panels.py`), QA (`tools/qa_panels.py`) → **G1 PASS** ; 4h pré-2015 écarté (données dégradées). Prochaine étape : M2.

- 2026-12-23 — M2 : `features/fx_features.py` (6 familles, 96 features 1h / 100 features 4h), `data/features/fx_1h_features.parquet` (1 856 977 × 96, 40 s) et `fx_4h_features.parquet` (481 699 × 100, 10 s), `docs/FEATURES.md`, 23 tests (dont perturbation du futur) → **G2 PASS** (35 tests verts). Prochaine étape : M3.

- 2026-12-23 — M3 : `labels/fx_labels.py` (L1, L1 cross-section, L3 triple-barrière k=1,5, L5 log-vol), `data/labels/fx_1h_labels.parquet` (1 856 977 × 16, 11,2 s) / `fx_4h_labels.parquet` (481 699 × 16, 2,6 s), `docs/LABELS.md`, 16 tests (L1/L5 recalculés, L3 cas par cas, purge/embargo, parquet) → **G3 PASS**.
- 2026-12-23 — M4 : `socle/{config,costs,engine,metrics,walkforward,registry}.py` ; `tools/run_baselines.py` → `reports/S0-baselines.md|json` (S0 : tsmom_5j −1,58 / tsmom_20j −1,33 / random −4,15 / equal_weight −0,85 en 1h) ; `docs/JUDGE.md` ; 24 tests → **G4 PASS** (77 tests verts, ruff 0).

- 2026-12-24 — M5 : `approaches/a1_mhtn/` (dataset, TCN MHTN, train, evaluate, configs, run, report) ; `.venv` torch 2.16.0+cpu ; 11 essais pré-enregistrés et exécutés (E03 non lancé) ; tous ≤ 0,09 de Sharpe, DSR ≤ 0,12 → **A1 MHTN NO-GO** ; `approaches/a1_mhtn/REPORT.md`, `reports/A1/*.json`, `reports/A1-MHTN.json` ; 100 tests verts (1 skip sans torch). Prochaine étape : M6 (A2 CGAT).

- 2026-12-24 — M6 : `approaches/a2_cgat/` (graphe biparti 25 instruments ↔ 11 devises, GAT dense 2 couches, 12 essais pré-enregistrés, 12 exécutés — meilleur Sharpe 0,36 (A2-E11), DSR ≤ 0,14 → **A2 CGAT NO-GO** ; `approaches/a2_cgat/REPORT.md`, `reports/A2/*.json`, `reports/A2-CGAT.json` ; 19 tests A2.
- 2026-12-24 — M7 : `approaches/a3_ppo_pf/` (PPO portefeuille, exécution open_{t+1}, walk-forward 9 folds, 12 essais pré-enregistrés, 12 exécutés — meilleur Sharpe −0,02 (A3-E15), DSR ≤ 0,02 → **A3 PPO-PF NO-GO** ; `approaches/a3_ppo_pf/REPORT.md`, `reports/A3/*.json`, `reports/A3-PPO-PF.json` ; 20 tests A3.
- 2026-12-24 — Diagnostic complet (hors registre, DEV seul) : `reports/DIAG_OROCHI_2026-12.md` + `reports/diag/*.json` + `diagnostics/*.py` ; A3 PPO-PF abandonné, spec refonte `docs/REFONTE-SPATIO-TEMPORELLE.md` ; exogènes `tools/ingest_exogenous.py` (+ `data/exog/MANIFEST.json`) ; registre inchangé (35 essais).
