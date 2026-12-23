# CHECKPOINT — Système composite (branche deep/sys)

## État
- [x] Étape 0 : lecture OBJECTIVE / COMMON / V2-COMPOSITE / V2-DEEP + REPORT A2/A4 + S0 + socle.
- [x] Étape 1 : `LIT.md` (HMM régimes, MoE/gating, vol targeting, crypto momentum/carry/reversal, diagnostic v0).
- [x] Étape 2 : `src/` (data, experts, regime HMM+seuils, gating, overlay, evaluate, system) + `run.py` + 8 tests verts (dont causalité HMM/overlay/experts, HMM fit sur train seul, gating train-only, équivalence moteur).
- [x] Étape 3 : batch 1 pré-enregistré (SYS-E01..E13, chaîne valide, n_trials=13) puis évalué.
- [ ] Étape 4 : batch 2 (overlay/gating/carry), ablations, 3 seeds.
- [ ] Étape 5 : `REPORT.md`, `reports/SYS.json`, `reports/SYS.md`.

## Batch 1 — chiffres OOS (DEV ≤ 2026-05-31, OOS 2086 j, net 5+1 bps + funding)
Référence reproduction exacte S0/A2/A4 dans notre pipeline : tsmom_30 0.7405 / DD 0.491 / x2 0.676 ; carry (A2-E08) 1.0679 / DD 0.520 / x2 0.860 ; meta (A4-E01) 0.9962 / DD 0.725 / x2 0.781.

| id | config | Sharpe | t | DSR(n=13) | DSRcum(60) | maxDD | x2 | turnover | sub-périodes |
|---|---|---|---|---|---|---|---|---|---|
| E01 | momentum + overlay | 0.660 | 1.58 | 0.451 | 0.224 | 0.184 | 0.617 | 0.036 | [1.23, 0.85, -0.31] |
| E02 | momentum + overlay sans throttle DD | 0.893 | 2.13 | 0.667 | 0.416 | 0.245 | 0.839 | 0.065 | [1.59, 0.86, 0.32] |
| **E03** | **carry + overlay** | **1.355** | **3.24** | **0.940** | **0.817** | **0.215** | **1.188** | 0.116 | [2.51, 0.09, 1.12] |
| E04 | meta + overlay | 0.676 | 1.62 | 0.465 | 0.228 | 0.147 | 0.599 | 0.035 | [1.22, 1.20, -0.46] |
| E05 | statique M.4 C.2 Meta.4 + overlay | 1.057 | 2.53 | 0.793 | 0.572 | 0.169 | 0.979 | 0.058 | [1.91, 1.21, 0.18] |
| E06 | statique M.5 C.25 Meta.25 + overlay | 1.043 | 2.49 | 0.783 | 0.558 | 0.174 | 0.970 | 0.060 | [1.94, 1.06, 0.17] |
| E07 | statique M.5 C.5 + overlay | 1.082 | 2.59 | 0.809 | 0.594 | 0.177 | 0.997 | 0.073 | [2.24, 0.19, 0.54] |
| E08 | gating HMM-2, 4 experts + overlay | 1.011 | 2.42 | 0.759 | 0.528 | 0.198 | 0.907 | 0.070 | [2.29, 0.61, -0.70] |
| E09 | gating seuils vol-2, 4 experts + overlay | 1.000 | 2.39 | 0.749 | 0.517 | 0.215 | 0.897 | 0.059 | [2.21, 0.15, -0.62] |
| E10 | gating HMM-2, M+C+Meta + overlay | 0.958 | 2.29 | 0.719 | 0.478 | 0.192 | 0.867 | 0.062 | [2.29, 0.39, -0.62] |
| E11 | gating seuils 4 états (vol×tendance) + overlay | 1.206 | 2.88 | 0.877 | 0.702 | 0.183 | 1.077 | 0.091 | [2.43, 0.60, 0.25] |
| E12 | gating HMM-2, momentum inverse-vol | 0.981 | 2.35 | 0.737 | 0.500 | 0.194 | 0.875 | 0.073 | [2.27, 0.58, -0.69] |
| E13 | statique E05 SANS overlay (ablation) | 1.219 | 2.91 | 0.891 | 0.718 | 0.451 | 1.024 | 0.356 | [1.93, 1.34, 0.24] |

## Lecture
- L'overlay fait son travail DD : E05/E13 0.451→0.169, E01 vs S0 0.491→0.184, E03 0.520→0.215. Coût Sharpe ~0.16 sur statique, ~0.23 sur momentum (throttle DD = whipsaw).
- **carry + overlay = meilleur candidat** (1.355, x2 1.188, DD 0.215, turnover 0.116, 3/3 sous-périodes positives). Verrou : DSR (0.940 à n=13 ; 0.817 en cumulé 47+13).
- Gating seuils 4 états (vol × tendance) = meilleur gated (1.206) ; gates apprennent : reversal en stress-down (0.65), meta en stress-up (0.43), carry en calme-up (0.59).
- Le plafond |w_i|=0.05 écrase l'expert meta (gross 0.08) → meta inopérant dans E04/E05 ; à corriger (max_weight=None ou meta différent).
- Momentum seul : throttle DD coûte 0.23 Sharpe (E01 0.66 vs E02 0.89) — le throttle devra être testé sans/avec sur les meilleurs candidats.

## Prochaine étape
Batch 2 (pré-enregistré) : ablations overlay sur carry (sans throttle, sans lissage, sans plafond, vol 20/30 %), gating seuils-4 carry/momentum, carry seul gated, carry-heavy statique, carry lag 2, E11 sans throttle, E11 vol 20 %.
