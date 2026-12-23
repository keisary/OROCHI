# CHECKPOINT — Système composite (branche deep/sys)

## État
- [x] Étape 0 : lecture OBJECTIVE / COMMON / V2-COMPOSITE / V2-DEEP + REPORT A2/A4 + S0 + socle.
- [x] Étape 1 : `LIT.md` écrit (HMM régimes, MoE/gating, vol targeting, crypto momentum/carry/reversal, diagnostic v0).
- [ ] Étape 2 : code src (data, experts, regime HMM+seuils, gating, overlay, evaluate) + tests.
- [ ] Étape 3 : pré-enregistrement batch 1 (`trials.jsonl`) puis évaluation.
- [ ] Étape 4 : raffinements, ablations, 3 seeds.
- [ ] Étape 5 : `REPORT.md`, `reports/SYS.json`, `reports/SYS.md`.

## Chiffres clés (à compléter)
- v0 : 9 approches, 47 essais, 0 GO ; tsmom_30 0.741 / t 1.77 / DD 0.491 ; A2-E08 1.068 / DD 0.520 / ×2 0.860 ; A4-E01 0.996 / DD 0.725 / ×2 0.781 ; A1-E03 0.992 / DD 0.519 ; A6-E01 0.798 / DD 0.612.
- Stratégie du chantier : experts = momentum (signe ret30, ± vol-scaled), carry (A2-E08 quintiles 20 % 7 j lag 1), reversal (−signe ret5), méta-filtre (A4 LGBM p>0.55) ; gating HMM 2 états / seuils vol-tendance estimé sur train (shrink 0.3) ; overlay vol target 25 % (rolling 30 j, causal), throttle DD 8/16 % plancher 0.25, plafond |w_i| 0.05, lissage α=0.4 ou bande.
- Hold-out jamais lu ; DEV ≤ 2026-05-31 (2458 dates, OOS 2086 j).

## Décision / prochaine étape
Écrire les modules `approaches/systeme/src/*.py`, tests pytest, puis pré-enregistrer le batch 1 (≤ 12 essais).
