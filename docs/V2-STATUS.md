# OROCHI v2 — état des chantiers

Référence : `docs/OBJECTIVE.md` (objectif, critères d'acceptation, règles de décision) ;
règles deep : `docs/briefs/V2-DEEP.md` ; juge : `docs/briefs/COMMON.md`.

| Chantier | Worktree | Branche | Builder (subagent) | Statut |
|---|---|---|---|---|
| A1 deep (Classeur) | .worktrees/a1_deep | deep/a1 | sa-0-3dfe8541 (deleg_1cde398e) | deep en cours |
| A2 deep (Porteur) | .worktrees/a2_deep | deep/a2 | sa-0-899246ea (deleg_faad3e2e) | deep en cours |
| A4 deep (Filtre) | .worktrees/a4_deep | deep/a4 | sa-1-c6ad0087 (deleg_faad3e2e) | deep en cours |
| A6 deep (Joueur) | .worktrees/a6_deep | deep/a6 | sa-1-1a14bc54 (deleg_1cde398e) | deep en cours |
| Système composite (régime + gating/H-MoE) | .worktrees/sys_deep | deep/sys | sa-0-ed1b72bb (deleg_b6aeccba) | deep en cours |

## Journal

- 2026-12-23 02:20 UTC — v0 screening clos (9/9 NO-GO, 47 essais, hold-out jamais ouvert).
  Critique : profondeur insuffisante (2–4 essais/approche, pas de réglage, 1 seed, pas d'ablation).
- 2026-12-23 02:35 UTC — v2 cadrée : `docs/OBJECTIVE.md` (critères d'acceptation + règles de
  décision par chantier) + `docs/briefs/V2-DEEP.md` (littérature → données → implémentation
  profonde → checkpoint). 4 worktrees deep créés (a1/a2/a4/a6) ; 4 builders deep lancés.
- 2026-12-23 02:45 UTC — brief composite `docs/briefs/V2-COMPOSITE.md` ; 5e builder lancé (sys_deep). 5 chantiers deep en cours.
