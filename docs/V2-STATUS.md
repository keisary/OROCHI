# OROCHI v2 — état des chantiers

Référence : `docs/OBJECTIVE.md` (objectif, critères d'acceptation, règles de décision) ;
règles deep : `docs/briefs/V2-DEEP.md` ; juge : `docs/briefs/COMMON.md`.

| Chantier | Worktree | Branche | Builder (subagent) | Statut |
|---|---|---|---|---|
| A1 deep (Classeur) | .worktrees/a1_deep | deep/a1 | sa-0-3dfe8541 (deleg_1cde398e) | deep en cours |
| A2 deep (Porteur) | .worktrees/a2_deep | deep/a2 | sa-0-899246ea (deleg_faad3e2e) | deep en cours |
| A4 deep (Filtre) | .worktrees/a4_deep | deep/a4 | sa-1-c6ad0087 (deleg_faad3e2e) | deep en cours |
| A6 deep (Joueur) | .worktrees/a6_deep | deep/a6 | sa-1-1a14bc54 (deleg_1cde398e) | deep en cours |
| Système composite (régime + gating/H-MoE) | — (supprimé) | deep/sys | sa-0-ed1b72bb (deleg_b6aeccba) | **mergé `6bf9c89`** — SYS-E32 : Sharpe 1.584 / t 3.79 / DSR(36) 0.951 / **DSRcum(83) 0.909** / DD 0.201 / x2 1.433 / turnover 0.110 ; review concordant NO-GO (1 bloquant = DSR cumulé, 1 majeur = dépendance funding) |

## Journal

- 2026-12-23 02:20 UTC — v0 screening clos (9/9 NO-GO, 47 essais, hold-out jamais ouvert).
  Critique : profondeur insuffisante (2–4 essais/approche, pas de réglage, 1 seed, pas d'ablation).
- 2026-12-23 02:35 UTC — v2 cadrée : `docs/OBJECTIVE.md` (critères d'acceptation + règles de
  décision par chantier) + `docs/briefs/V2-DEEP.md` (littérature → données → implémentation
  profonde → checkpoint). 4 worktrees deep créés (a1/a2/a4/a6) ; 4 builders deep lancés.
- 2026-12-23 02:45 UTC — brief composite `docs/briefs/V2-COMPOSITE.md` ; 5e builder lancé (sys_deep). 5 chantiers deep en cours.
- 2026-12-23 03:10 UTC — Système composite livré (36 essais, branche deep/sys, 9 tests, rejeu 1m38 identique). Candidat **SYS-E32** (momentum 0.20 / carry 0.80 + overlay vol target 25 %, throttle DD 8/16 %, plafond |w_i| 0.05, lissage 0.4) : Sharpe net OOS 1.584, t 3.79, DSR(36 essais SYS) 0.951, **DSR cumulé (47 v0 + 36 = 83) 0.909 < 0.95 → NO-GO littéral**, maxDD 0.201, ×2 1.433, turnover 0.110/j, 3/3 sous-périodes positives, toutes années > 0. Overlay = levier DD confirmé (0.44–0.52 → 0.18–0.22) ; gating régime = robustesse inter-périodes (E35 [2.63,1.15,0.33]) pas de Sharpe en plus. Reviewer lancé (deleg_ebbfa3b7).
- 2026-12-23 03:40 UTC — Review SYS rendue (concordant NO-GO ; 1 bloquant = DSR cumulé 0.909 ; 1 majeur = 42 % du P&L en funding ; rejeu identique, overlay causal vérifié par perturbation futur). Mergée sur main `6bf9c89`. Deep-dives A1/A2/A4/A6 encore en cours (~75 min).
