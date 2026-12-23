# A2 — CHECKPOINT (deep/a2)

## État courant — étape 1 (LIT) terminée, étape 2 (données/features) en cours

- **Branche** : `deep/a2` (worktree `D:/OROCHI/.worktrees/a2_deep`), v0 mergée dans l'historique
  (`approaches/a2_porteur/` contient la v0 : 14 essais A2-E01..E14, 20 tests, NO-GO).
- **Fait** : lecture OBJECTIVE/COMMON/V2-DEEP/A2/REPORT/REVIEW ; `LIT.md` (littérature + diagnostic
  v0 recalculé).
- **Chiffres clés (v0, E08, OOS 2086 j)** : moteur 1,068 / t 2,55 / DSR 0,788 / DD 0,520 ;
  **réaliste `f_{t+1}` : 0,933 / 2,23 / 0,686 / 0,537** ; turnover 0,272 ; décomposition réaliste :
  prix +5,5 %/an, frais −5,9 %/an, funding +27,2 %/an, net +26,8 %, vol 28,7 %.
- **Diagnostic** : (1) biais de convention `w_t·f_t` vs `w_t·f_{t+1}` (+0,13 Sharpe indu) ;
  (2) crashes = squeezes de nouveaux listings (MYX +298 % le 2025-09-07, WIF +49 % le 2024-02-29) ;
  noms ≤ 90 j = 9,1 % des obs mais −11,3 % du P&L ; (3) verrou DSR : il faut ~1,56 de Sharpe annuel
  avec 27 essais (T=2086, skew −0,46, kurt 14) ; (4) turnover 5,9 %/an de frais ; (5) beta marché ≈ 0.
- **Décision** : deep-dive en convention réaliste `f_{t+1}` ; construire les features (âge,
  momentum court, vol, squeeze), implémenter les overlays (vol targeting, no-trade band, min-age,
  inv-vol, cap), pré-enregistrer un batch de variantes AVANT évaluation, puis nested walk-forward,
  ≥ 3 variantes/seeds, ablations.
- **Prochaine étape** : étendre `src/signals.py` (min_age, lag 0, invvol, band, squeeze, vol target),
  maj tests, puis `preregister_v2.py` (batch E15..E27) et évaluation.

## Journal

- 2026-12-23 ~02:35 : LIT.md + diagnostic v0 (scripts scratch hors dépôt). Commit LIT.
- 2026-12-23 ~02:45 : (à venir) features/overlays dans src + tests.
- 2026-12-23 : (à venir) pré-enregistrement batch 2 (E15+) puis évaluation.
- 2026-12-23 : (à venir) batch 3 (nested, seeds, ablations), verdict, REPORT.md v2, reports/A2.json.
