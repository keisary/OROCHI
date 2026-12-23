# A4 « Le Filtre » — Revue indépendante (reviewer)

Branche `approach/a4_filtre` (HEAD `f78e911`), worktree `D:/OROCHI/.worktrees/a4_filtre`.
Références : `docs/briefs/COMMON.md`, `docs/briefs/A4.md` (main).

## Verdict concordant : OUI — NO-GO (n_trials = 2)

Meilleur essai pré-enregistré A4-E01 (seuil 0.55) : Sharpe 0.996, t 2.38, DSR 0.974 (passent) ;
**maxDD 0.725** (> 0.25) et **Sharpe ×2 0.781** (< 0.80) échouent. A4-E02 (0.60) : 0.943 / 2.25 /
0.962 / maxDD 0.639 / ×2 0.739 — mêmes portes en échec. GO ssi tous les seuils passent → NO-GO.
Le filtre bat tsmom_30 (0.741 / 1.77, recalculé sur la même OOS dev, n_trials=2).

## Findings

### Bloquant (0)
- Aucun.

### Majeur (0)
- Aucun.

### Mineur (4)
1. **Seuils « bat tsmom_30 » codés en dur à 0.80 / 2.00** (`src/evaluate.py::gate_checks`) au lieu
   de la référence dev 0.741 / 1.77 ; REPORT.md mélange seuil (>0.80) et comparaison (>0.741).
   Plus strict, aucun effet sur le verdict.
2. **Traçabilité des diagnostics** : AUC 0.623, taux de succès 29.2 %/29.9 % vs 18.8 % et ligne de
   référence tsmom_30 (DSR 0.893, ×2 0.676, turnover 0.182) ne figurent pas dans `reports/A4.json` ;
   recalcul indépendant = valeurs exactes, mais un run seul ne les produit pas.
3. **Pré-enregistrement auto-attesté** : les 2 essais portent le même horodatage 02:02:25Z (écrits
   en un lot) ; chaîne SHA-256 valide, mtime trials 02:02:25 < `reports/A4.json` 02:02:52, mais
   aucun ancrage externe ; les 4 commits sont regroupés à 02:08:34–39Z.
4. **Hold-out** : le parquet complet est chargé en mémoire puis tronqué (`truncate_dev`) avant tout
   calcul ; aucune valeur > 2026-05-31 n'entre dans features/labels/évaluation.

## Vérifications exécutées

```
cd /d/OROCHI/.worktrees/a4_filtre
PY="C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe"
"$PY" -m pytest approaches/a4_filtre/tests -v
→ 15 passed in 3.29s
"$PY" -m approaches.a4_filtre.run --out $SCRATCH/A4_review.json   (12 s)
→ A4-E01 thr=0.55: sharpe=0.996 t=2.38 dsr=0.974 maxdd=0.725 x2=0.781 turn=0.598 sel=5496
→ A4-E02 thr=0.6:  sharpe=0.943 t=2.25 dsr=0.962 maxdd=0.639 x2=0.739 turn=0.498 sel=3841
→ verdict=NO-GO n_trials=2 n_oos=2086
diff reports/A4.json vs scratch → IDENTICAL (md5 4507b4ae7e424470b628f329daa40eab)
```

- **Look-ahead** : labels = chemin high/low t+1…t+14 (barre t exclue, même-barre → 0 conservateur),
  features ≤ t (vol20, ret5/30, funding z 7j, taker, SMA20, âge, z_qvol30, dispersion, beta 60j) ;
  entraînement du fold purgé `t+14 < test_start` (train ≤ tr_e−8, test dès tr_e+7) ;
  `w_t` appliqué à t→t+1 (`engine.py`) ; dernière barre dev à rendement 0 (pas de lecture juin).
- **Pré-enregistrement** : `verify_chain=True`, `count_trials=2`, IDs A4-E01/E02, seuils 0.55/0.60.
- **Protocole** : top-50 médiane 30j hist≥30 (règle `tools/run_baselines.py` identique) ;
  `CostModel(5,1)` ×1/x2 + funding ; `purged_splits(365,90,7)` = 24 folds, OOS 2086 j
  (2020-09-14 → 2026-05-31) ; 2458 dates dev ; `summarize_metrics(..., n_trials=2)`.
- **Chiffres REPORT.md vs A4.json** : concordants aux arrondis (0.9962/2.3816/0.9737/0.7254/
  0.7805/0.598/+1038 % ; E02 0.9426/2.2534/0.9625/0.6394/0.7391/0.4975/+698 %).
  Recalcul indépendant : positifs 18.91 %, win rate OOS 18.80 %, AUC 0.623, 29.16 %/29.85 %,
  4.85/4.18 noms par jour investi, tsmom_30 dev 0.741/1.77/0.893/0.491/0.676/0.182.
- **Allowlist** : `git diff --name-only 5e1e132..HEAD` = `approaches/a4_filtre/**` +
  `reports/A4.json` uniquement ; `git status --short` vide avant revue.

## Recommandation : **merge**

Aucun bloquant ni majeur ; verdict NO-GO conforme aux seuils, run reproductible bit à bit, 15 tests verts.

## Points non vérifiés

- Impossible de prouver par le dépôt qu'aucun run exploratoire n'a précédé 02:02:25Z (chaîne
  auto-attestée, seuls les mtimes des fichiers en témoignent).
- Accès au hold-out hors code non auditable (aucun log/checkpoint) ; troncature vérifiée dans le code
  et par la date max 2026-05-31.
- Qualité/fraîcheur des données parquet non auditée (colonnes et dimensions contrôlées seulement).
