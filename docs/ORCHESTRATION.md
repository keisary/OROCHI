# OROCHI — orchestration (Phase 2)

Branches d'approche : `approach/aN` ; worktrees : `.worktrees/aN` (créés depuis main).
Briefs : `docs/briefs/COMMON.md` + `docs/briefs/A1.md` … `A9.md`.
L'orchestrateur est le seul à écrire sur `main`.

| Approche | Branche | Worktree | Builder (subagent) | Reviewer | Statut | Verdict | Merge |
|---|---|---|---|---|---|---|---|
| A1 Le Classeur | approach/a1_classeur | — (supprimé) | sa-0-7ae17d3b (deleg_33ee601c) | sa-0-cec534bb (deleg_f0d883a5) | merged | NO-GO (E03 Sharpe 0.992 / t 2.37 / DSR 0.912 / DD 0.519 / x2 0.468 ; n=4) ; review concordant 0 bloquant, fix S0 dev appliqué | 76dac91 |
| A2 Le Porteur | approach/a2_porteur | — (supprimé) | sa-1-66dd447a (deleg_33ee601c) | sa-1-ae4c74ec (deleg_f0d883a5) | merged | NO-GO (E08 Sharpe 1.068 / t 2.55 / DSR 0.788 / DD 0.520 / x2 0.860 ; n=14, PBO 0.238) ; review concordant 0 bloquant, fix S0 dev appliqué | d93dc97 |
| A3 Le Trend | approach/a3_trend | — (supprimé) | sa-2-79352234 (deleg_33ee601c) | sa-2-6adc1649 (deleg_f0d883a5) | merged | NO-GO (E01 Sharpe 0.548 / t 1.31 / DSR 0.788 / DD 0.453 ; n=2) ; review concordant 0 bloquant | 1ae47a2 |
| A4 Le Filtre | approach/a4_filtre | — (supprimé) | sa-0-b7d8b69b (deleg_5b13e731) | (reviewer 403 → REVIEW.md écrit, commité par orchestrateur) | merged | NO-GO (E01 Sharpe 0.996 / t 2.38 / DSR 0.974 / DD 0.725 / x2 0.781 ; n=2) ; 0 bloquant, 4 mineurs | 4a26776 |
| A5 Le Monde | approach/a5_monde | — (supprimé) | sa-1-70c23011 (deleg_5b13e731) | orchestrateur (crédits subagents épuisés) | merged | NO-GO (E03 augmenté 0.068 < E02 réel 0.158 ; n=6 ; bootstrap retenu, DDPM KO TSTR) ; review 0 bloquant, fix S0 dev | 98ee808 |
| A6 Le Joueur | approach/a6_joueur | — (supprimé) | sa-2-35477e37 (deleg_5b13e731, KO 403 vers 03:01 après src/) | orchestrateur | merged | NO-GO (E01 Sharpe 0.798 / t 1.91 / DSR 0.918 / DD 0.612 / x2 0.262 ; n=2 ; E02 0.537) ; orchestrateur : tests 8, run.py, prereg, rapport | e1e0546 |
| A7 Le Réseau | approach/a7_reseau | — (supprimé) | sa-0-551fccec (deleg_d2855060) | sa-0-298abbf4 (deleg_b545ca9a) | merged | NO-GO (E01 Sharpe −0.600 / t −1.43 / DSR 0.002 ; n=4 ; GCN ≤ MLP) ; review concordant 0 bloquant 0 majeur | 8a4efc8 |
| A8 L'Œil | approach/a8_oeil | — (supprimé) | sa-1-43c31c46 (deleg_d2855060) | sa-1-ffdabb64 (deleg_b545ca9a) | merged | NO-GO (E04 Sharpe 0.166 / t 0.23 / DSR 0.099 / DD 0.183 / x2 −0.108 ; n=9) ; review concordant 0 bloquant, 2 majeurs doc/n_trials | 7c3a891 |
| A9 Le Lecteur | approach/a9_lecteur | — (supprimé) | sa-2-b431fb57 (deleg_d2855060) | sa-2-ae79abcf (deleg_b545ca9a) | merged | NO-GO exploratoire (E01 Sharpe 0.443 / t 1.06 / DSR 0.503 ; n=4) ; review concordant 0 bloquant | 55848b8 |

## Journal

- 2026-12-22 01:50 UTC — Phase 1 terminée (46 tests verts, S0 baselines publié) ; 9 worktrees créés ; briefs écrits ; lancement des builders.
- 2026-12-22 02:00 UTC — fix `.gitignore` (`/data/` seulement) : `socle/data/*.py` était ignoré et non commité ; worktrees fast-forward sur main. 9 builders lancés (3 délégations : A1–A3, A4–A6, A7–A9).
- 2026-12-22 02:05 UTC — CORRECTIF hold-out : S0 recalculé DEV ONLY (`--dev-end 2026-05-31`, 2086 j) → tsmom_30 Sharpe 0.74 / t 1.77 ; `steer` envoyé aux 9 builders (tronquer le panel à ts ≤ 2026-05-31) ; COMMON.md mis à jour ; `docs/universe_seed.md` ajouté.
- 2026-12-22 02:25 UTC — A1/A2/A3 builders terminés (3 NO-GO sur seuils : DSR et maxDD) ; reviewers lancés (deleg_f0d883a5).
- 2026-12-22 02:35 UTC — A7/A8/A9 builders terminés (3 NO-GO ; A8 a téléchargé 9,45 M barres 5m dans data/intraday_a8/) ; reviewers lancés (deleg_b545ca9a).
- 2026-12-22 02:50 UTC — Revues A1/A2/A3 rendues : 0 bloquant, concordantes NO-GO. A3 recommandée « merge » → mergée (`1ae47a2`), worktree supprimé. A1/A2 : 1 majeur chacune (S0 du worktree périmé, hold-out inclus) → builders relancés pour corriger (rebase sur main + refs S0 dev, sans réentraînement).
- 2026-12-22 02:57 UTC — A2 fix-review livré (rebase main, refs S0 dev, tableaux, autocorr, run relancé, 20 tests) → mergée (`d93dc97`), worktree supprimé.
- 2026-12-22 03:05 UTC — Revues A7/A8/A9 rendues (0 bloquant, concordantes NO-GO, merge recommandé) → mergées : A7 `8a4efc8`, A8 `7c3a891`, A9 `55848b8` ; worktrees supprimés. A1 fix livré (rebase, refs S0 dev, 15 tests) → mergée `76dac91`.
- 2026-12-22 03:10 UTC — A4 mergée (`4a26776`, REVIEW.md du reviewer non commité à cause du 403 → commité par l'orchestrateur). A5 revue par l'orchestrateur (rejeu 6 min identique, 24 tests, fix refs S0 dev −0.88→−0.239) → mergée (`98ee808`).
- 2026-12-22 03:15–23:55 UTC — coupure facturation du provider (`HTTP 403 Insufficient balance`) : subagents indisponibles. A6 (builder KO après 61 appels, src/ écrit : data, env, model, ppo, walkforward) repris par l'orchestrateur : tests (8 verts, dont no-lookahead panel réel), run.py, corrections seuils S0 dev, pré-enregistrement A6-E01/E02, smoke 2 folds OK.
- 2026-12-22 23:59 UTC — A6 run complet lancé en tâche de fond (24 folds × 3 seeds × 2 essais, CUDA).
- 2026-12-23 01:21 UTC — A6 run complet terminé (score E01 Sharpe 0.798, E02 0.537 → NO-GO) ; README/REPORT écrits ; commit `e6c31b3` ; merge `e1e0546` (conflit `approaches/__init__.py` résolu en docstring neutre) ; worktree supprimé.
- 2026-12-23 01:40 UTC — Agrégation finale : 9 approches, **47 essais**, chaîne valide. `reports/FINAL.md` + `reports/DAILY.md` écrits. **Verdict global : 0/9 GO → hold-out jamais ouvert.** Phase 2 et Phase 3 closes.

## État final (2026-12-23)

- 9/9 approches mergées sur main (A1–A9), toutes NO-GO ; hold-out 2026-06-01 → 2026-12-21 intact.
- n_trials total = 47 (`registry/trials.jsonl`).
- Rapport final : `reports/FINAL.md`. Rapport quotidien : `reports/DAILY.md`.
