# SYS — Système composite (régime + gating/MoE + overlay) — résumé

**Verdict : NO-GO** (critère littéral OBJECTIVE v2 : DSR ≥ 0.95 sur `n_trials` TOTAL cumulé ;
47 v0 + 36 SYS = 83 → 0.909). **Meilleur candidat pré-enregistré : SYS-E32** — en dessous.

| Critère OBJECTIVE | Seuil | SYS-E32 | Statut |
|---|---|---|---|
| Sharpe net OOS | ≥ 0.8 | **1.584** | ✔ |
| t | ≥ 2 | **3.79** | ✔ |
| DSR (n_trials SYS = 36) | ≥ 0.95 | **0.951** | ✔ (limite) |
| DSR (n_trials TOTAL cumulé = 83) | ≥ 0.95 | 0.909 | ✘ |
| maxDD | < 0.25 | **0.201** | ✔ |
| Sharpe coûts ×2 | ≥ 0.8 | **1.433** | ✔ |
| bats tsmom_30 (0.741) / random (−0.239) | — | 1.584 | ✔ |
| turnover | ≤ 1.0/j | 0.110 | ✔ |
| sous-périodes positives | ≥ 2/3 | 3/3 (3.16 / 0.09 / 1.12) | ✔ |
| réplication | ≥ 3 variantes | E32 1.584, E29 1.582, E20 1.508, E31 1.508 (min 1.237) | ✔ |

- **Candidat** : momentum 0.20 + carry 0.80 (quintiles funding 7 j lag 1) + overlay (vol cible
  25 %, throttle DD 8/16 %, plafond |w_i| 0.05, lissage 0.4). Décomposition : gross 4.67,
  frais −0.66, funding +2.88, net 6.89 bps/j ; Sharpe brut 1.735 ; en funding économique
  f_{t+1} : Sharpe 1.525 / t 3.65 / DD 0.206 / ×2 1.374.
- **Gating / régime** : HMM-2 1.011 (E08) n'améliore pas le statique ; seuils 4 états
  vol×tendance : E11 1.206, E24 (sans reversal) 1.457, E35 (vol 30 %) 1.481, sous-périodes
  plus équilibrées [2.63, 1.15, 0.33] mais Sharpe global < E32. Gates appris : reversal en
  stress-down 0.65, meta en stress-up 0.43, carry en calme-up 0.59.
- **Ablations** : overlay = levier DD (DD 0.436 → 0.197 ; carry 0.520 → 0.215 ; throttle DD
  décisif : E14 0.429 → E03 0.215) ; lissage = frais (E15 1.181 → 1.355) ; plafond 0.05
  écrase meta (E04 gross 0.08) mais 0.15 le restaure (E28 1.409) ; reversal inutile.
- **Limites** : 42 % du net = funding ; 2022-06→2024-06 plat (Sharpe 0.09) ; PBO 0.548
  (17 configs statiques) ; DSR cumulé 0.909 (il faudrait Sharpe ~1.71 à n=83) ; maxDD 0.201
  proche de 0.25 ; hold-out non ouvert.
- **n_trials = 36** (trials.jsonl, chaîne valide) ; DEV ≤ 2026-05-31 ; 8 tests verts ;
  repro : `"$PY" -m approaches.systeme.run --out reports/SYS.json`.
