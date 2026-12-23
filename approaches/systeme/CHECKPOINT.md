# CHECKPOINT — Système composite (branche deep/sys) — FINAL

## État
- [x] LIT.md · src/ (data, experts, regime HMM+seuils, gating, overlay, evaluate, system) · run.py · diagnose.py · 8 tests verts.
- [x] 36 essais pré-enregistrés en 3 batches (SYS-E01..E36, chaîne SHA-256 valide) puis évalués.
- [x] REPORT.md, README.md, reports/SYS.json, reports/SYS.md, results/trials_results.json, results/diagnostics.json.
- [x] Budget : 36/40 essais (arrêt volontaire : +4 essais ne pouvaient pas combler DSR cumulé et auraient dégradé DSR SYS).

## Résultat final
- **SYS-E32** (momentum 0.20 / carry 0.80 + overlay VT25, throttle DD 8/16, cap 0.05, α 0.4) :
  Sharpe **1.584**, t **3.79**, DSR(n=36) **0.951**, DSRcum(n=83) **0.909**, maxDD **0.201**,
  Sharpe ×2 **1.433**, turnover **0.110**, sous-périodes **[3.16, 0.09, 1.12]**, toutes années > 0.
- Gates OBJECTIVE : tout ✔ sauf **DSR cumulé 47+36=83 (0.909 < 0.95)** → **NO-GO littéral** ;
  GO si DSR compté sur les seuls 36 essais SYS (0.951 ≥ 0.95).
- Meilleurs gated : E35 1.481 (sous-périodes [2.63, 1.15, 0.33]), E24 1.457 ([2.53, 1.20, 0.35]),
  E28 1.409 (cap 0.15) ; HMM-2 E08 1.011 ; seuils-4 E11 1.206.
- Diagnostics : 42 % du net = funding (2.88/6.89 bps/j) ; f_{t+1} → 1.525 ; carry lag 2 1.288 ;
  PBO 0.548 (17 statiques) ; HMM dwell ~41 j, corr vol future 0.19 ; hold-out jamais lu.

## Décision / suite
Chantier terminé (non concluant au sens OBJECTIVE strict ; candidat fort pour l'orchestrateur).
Rien à reprendre : `REPORT.md` + `reports/SYS.json` contiennent tout.
