# STATUS — OROCHI FX intraday (v2)

| phase | état | commit / note |
|---|---|---|
| M0 — Nettoyage & refonte | ✅ fait (2026-12-23) | branches v1 supprimées ; `archive/v1_crypto/` ; docs v2 |
| M1 — Données | ✅ fait (2026-12-23) | `fx_1h` 1 856 977 l. · `fx_4h` 481 699 l. (2015→) ; `reports/DATA_QUALITY.md` G1 PASS ; 12 tests verts |
| M2 — Features | ✅ fait (2026-12-23) | `features/fx_features.py` : 96 (1h) / 100 (4h) features ; `docs/FEATURES.md` ; 23 tests ; G2 PASS |
| M3 — Labels | ⏭️ **prochaine** | L1 / L3 / L5 pour les 8 couples (TF, h) + tests |
| M4 — Juge & baselines | ⬜ | |
| M5 — A1 MHTN | ⬜ | |
| M6 — A2 CGAT | ⬜ | |
| M7 — A3 PPO-PF | ⬜ | |
| M8 — Hold-out | ⬜ | |

## Données présentes dans `data/` (hors git)
- `panels/duka_1d.parquet` (93 instr., 2003 → 2026-12-19, bid+ask)
- `panels/duka_1h.parquet` (93 instr., 2015 → 2026-12-18, **bid seul** — ask à télécharger)
- (v1) `panels/crypto_1d.parquet`, `funding_1d.parquet`, `_raw_binance/`, `intraday_a8/` — archive

## Journal
- 2026-12-23 — M0 : suppression des 16 branches v1 (il reste `main`), réorganisation
  `archive/v1_crypto/`, création `docs/{ROADMAP,OBJECTIVE,CONVENTIONS,STATUS}.md`,
  README v2. Prochaine étape : M1.

- 2026-12-23 — M1 : téléchargé 1h ask + 4h bid/ask (25 instr.) via `D:/SKULD/scripts/download_data.py` ; panneaux mid construits (`tools/build_panels.py`), QA (`tools/qa_panels.py`) → **G1 PASS** ; 4h pré-2015 écarté (données dégradées). Prochaine étape : M2.

- 2026-12-23 — M2 : `features/fx_features.py` (6 familles, 96 features 1h / 100 features 4h), `data/features/fx_1h_features.parquet` (1 856 977 × 96, 40 s) et `fx_4h_features.parquet` (481 699 × 100, 10 s), `docs/FEATURES.md`, 23 tests (dont perturbation du futur) → **G2 PASS** (35 tests verts). Prochaine étape : M3.
