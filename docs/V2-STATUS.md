# OROCHI v2 — état des chantiers

Référence : `docs/OBJECTIVE.md` (objectif, critères d'acceptation, règles de décision) ;
règles deep : `docs/briefs/V2-DEEP.md` ; juge : `docs/briefs/COMMON.md`.

| Chantier | Worktree | Branche | Builder (subagent) | Statut |
|---|---|---|---|---|
| A1 deep (Classeur) | .worktrees/a1_deep | deep/a1 | sa-0-3dfe8541 (deleg_1cde398e) | terminé — NO-GO (E05 0.622 / DSR 0.486 / DD 0.319 ; n=9) ; rapport v2 commité `ade3bff` |
| A2 deep (Porteur) | — (supprimé) | deep/a2 → **mergé `c63cac0`** | sa-0-899246ea (deleg_faad3e2e) | **hold-out ouvert une fois : NON CONFIRMÉ (Sharpe 0.15, +0.62 % vs tsmom 1.66) → pas de v1** ; dev GO candidat E38 (1.892 / t 4.52 / DSR40 0.991 / DSR n=114 0.976 / DD 0.194 / ×2 1.523 / turnover 0.293 ; 5 variantes passantes E35–E39 ; 40 essais) ; rejeu 2m58 identique ; reviewer en cours (deleg_3f826d79) |
| A4 deep (Filtre) | .worktrees/a4_deep | deep/a4 | sa-1-c6ad0087 (deleg_faad3e2e) | terminé — NO-GO (aucun nouvel essai OOS ; diag : book 4,85 noms/j, DD 0.725, 2024-26 Sharpe 0.06 ; code v2 + nested + 13 features) |
| A6 deep (Joueur) | — (supprimé) | deep/a6 → **mergé `7996189`** | sa-1-1a14bc54 (deleg_1cde398e) puis reprise sa-0-82e22984 (deleg_00371152) | terminé — **NO-GO** (E03 0.79995 / t 1.91 / DSR 0.869 / DSRcum 0.239 / DD 0.424 / ×2 0.761 / turnover 0.072 ; n=3, cum 116) ; le PPO reste sous son prior momentum (inner 0.580 vs ancre 0.953 ; corr poids 0.905) |
| Duka deep (v3 — multi-actifs daily) | — (supprimé) | deep/duka → **mergé `6785e12`** | sa-0-e851353e (deleg_1350d343) | **terminé — NO-GO** (23 essais ; meilleur E23 0.338 ; E03 primaire −0.482 ; baseline TSMOM 12m E01 −0.115 ; coûts = tout ; univers low-cost = 48 instr. ; holdout 2019-2026 **intact** non ouvert) |
| **Duka1h deep (v4 — intraday 1h : overnight/session/momentum)** | .worktrees/duka1h_deep | deep/duka1h | sa-0-815db636 (deleg_5995a9ee) | **lancé** — panel `duka_1h` construit (93 instr., 2015→2026-12-18, 5,41 M barres) ; DEV ≤ 2020-12-31, HOLDOUT 2021-01-01 → 2026-12-18 intact ; brief `docs/briefs/V4-DUKA-1H.md` |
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
- 2026-12-23 04:00 UTC — Deep-dives A1/A4/A6/A2 rendus (A2 et A6 «status unknown» après sortie du owner ; fichiers commités par l'orchestrateur). A2 deep : **1er candidat GO** (E38) — DSR recalculé par l'orchestrateur à n_trials cumulé 114 = 0.9761 (≥ 0.95) ; rejeu identique 2m58 ; tests 32 verts. Reviewer A2 lancé. A1 deep NO-GO (v2 0.622), A4 deep NO-GO (pas de nouvel essai), A6 deep incomplet (à reprendre depuis CHECKPOINT.md). n_trials cumulé projet : 47 v0 + 36 SYS + 5 A1 deep + 26 A2 deep = 114.
- 2026-12-23 08:15 UTC — Review A2 deep : GO concordant (0 bloquant, 1 majeur = biais séquentiel, 5 mineurs) → mergé `c63cac0`. Protocole hold-out écrit + commité (`b8d68e8`) puis **hold-out ouvert UNE fois** : A2-E38 → Sharpe 0.15, t 0.11, maxDD 0.078, total +0.62 %, ×2 −0.29 ; tsmom_30 même période 1.66 (+40.3 %). **CANDIDAT NON CONFIRMÉ — OROCHI v1 : aucun système déployable.** Entrée A2-HOLDOUT ajoutée à trials.jsonl (n=41) ; n_trials cumulé 115.
- 2026-12-23 08:30 UTC — Après l'échec hold-out crypto : nouveau chantier **Dukascopy multi-actifs** (seul hors-échantillon propre restant : panel `duka_1d`, 93 instruments, 2003→2026). Brief `docs/briefs/V3-DUKA.md` commité (`285ca5c`), worktree `duka_deep` créé, builder lancé (deleg_1350d343). DEV ≤ 2018-12-31 ; holdout 2019-01-01 → 2026-12-19 jamais lu.
- 2026-12-23 08:50 UTC — Reprise A6 deep terminée (24 folds × 5 seeds, 379 s) : E03 Sharpe 0.79995 (seuil 0.80), t 1.91, DSR 0.869, DD 0.424, ×2 0.761 → NO-GO ; poids OOS corrélés 0.905 au momentum → le signal est le prior, pas l'agent. Mergé `7996189`, 16 tests. En attente : builder Dukascopy (deep/duka).
- 2026-12-23 09:10 UTC — Chantier Dukascopy daily rendu : NO-GO (n_trials DUKA 23, cumul 139). Données corrompues signalées (USDZAR, sentinelles USDDHK/MXN, spreads négatifs ITA/EUS/ESP) ; brique réutilisable : trend lent non-FX (E23 0.338). Mergé `6785e12`, registry 139. Enchaînement : panel `duka_1h` importé (5,41 M barres) + chantier **intraday 1h** (overnight drift / session / momentum intraday) lancé — DEV 2015-2020, holdout 2021-2026 intact.
