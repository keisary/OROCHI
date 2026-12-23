# STATUS — OROCHI FX intraday (v2)

| phase | état | commit / note |
|---|---|---|
| M0 — Nettoyage & refonte | ✅ fait (2026-12-23) | branches v1 supprimées ; `archive/v1_crypto/` ; docs v2 |
| M1 — Données | ⏭️ **prochaine** | télécharger 1h ask + 4h bid/ask (25 instr.) — `D:/SKULD/scripts/download_data.py` |
| M2 — Features | ⬜ | |
| M3 — Labels | ⬜ | |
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
