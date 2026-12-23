# A7 — Le Réseau : revue indépendante (reviewer)

## Verdict
- **Verdict annoncé : NO-GO** (E01 Sharpe net OOS −0.600, t −1.43, DSR 0.002, maxDD 0.924, ×2 −0.852 ; GCN ≤ MLP −0.551).
- **Verdict concordant : OUI**. Aucun seuil de survie n'est atteint, le GCN ne bat pas le MLP apparié ; NO-GO conforme aux seuils COMMON.

## Findings

### Bloquant
Aucun.

### Majeur
Aucun.

### Mineur
1. **Références de seuils incohérentes avec COMMON.md** : `compute_verdict` teste `beats_tsmom_30` contre 0.80/2.00 (table S0 complète, hold-out inclus) et `beats_random_5_5` contre −0.88. COMMON.md cite tsmom_30 0.74/1.77 (S0 dev) et random_5_5 −0.24 ; le rapport affirme à tort que COMMON cite 0.80/2.00. Les deux valeurs utilisées sont plus strictes → aucun risque de faux GO ; avec −0.24 le critère random échouerait aussi (8/8 au lieu de 7/8). Verdict inchangé.
2. **Poids nuls hors fenêtres OOS** : le portefeuille entre/sort à chaque frontière de fold (24 folds) ; l'entrée est facturée dans l'OOS, la sortie non, et `summarize_metrics` exclut la 1re ligne du turnover. Biais conservateur et faible (~0.02/j de turnover), identique pour toutes les variantes ; ne change pas le verdict.
3. **Doc vs code** : README/REPORT décrivent `H2 = Â H1 W2` sans non-linéarité, le code applique `relu` à chaque couche GCN. Détail de rédaction, test `test_gcn_layer_matches_reference_formula` conforme au code.

## Vérifications effectuées
- **Look-ahead** : features `ret_1/5/30`, `vol_30`, `funding_7`, `log_qv` en t n'utilisent que des barres ≤ t ; corrélations 30 j sur `[t-29, t]` (diag 0, positives, top-k symétrisé) ; cible `fwd_ret_7` décalée de −7 en `shift(-7)` ; purge supplémentaire des 7 derniers jours du train (en plus de l'embargo) ; poids fixés à la clôture de t, appliqués au rendement t→t+1 (moteur socle). Probe indépendante sur panel réel : dataset tronqué au 2021-05-31 vs 2023-05-31 → `X`, `C`, `mask`, symboles sélectionnés identiques sur les 632 dates (seuls `y`/`ymask` des 7 dernières lignes diffèrent, faute de futur). OK.
- **Pré-enregistrement** : `verify_chain=True`, `count_trials=4`, 4 entrées horodatées 2026-12-22T02:13:59Z, chaîne SHA-256 valide ; commit prereg 5b13fd0 (02:14:11) antérieur au commit d'évaluation 2e9628e (02:27:38) ; `run.py` refuse de tourner si un id du slate manque. Les 4 essais (échecs inclus) sont comptés dans n_trials=4 et le DSR. OK.
- **Protocole** : univers top-50 volume quote médian 30 j + historique ≥ 30 j reproduit à l'identique de `tools/run_baselines.py` ; coûts taker 5 bps + slippage 1 bp sur turnover + funding journalier, stress ×1.5/×2 via `CostModel.scaled` ; walk-forward purgé 365/90/7 via `purged_splits` ; panel tronqué à `ts <= 2026-05-31` UTC (`last=2026-05-31`, hold-out non utilisé dans features/labels/splits/évaluation) ; OOS 2020-09-14 → 2026-05-31, 2086 jours ; contrôle MLP apparié présent (même archi 2×32, 1313 params, même seed/cible/portefeuille). OK.
- **Tests** : 21 tests verts (dont `test_no_lookahead.py` : décalage d'1 bar change prédictions/poids, perturbation du futur sans effet sur X/C ; `test_graph.py` : symétrie, diag nul, normalisation, shapes ; `test_pipeline.py` : seuils, GCN≤MLP → NO-GO).
- **Chiffres** : REPORT.md = reports/A7.json = reports/A7.md (diff identique) sur toutes les métriques, essais, dates et n_trials ; « 7 critères sur 8 échouent » conforme au JSON.
- **Allowlist** : `git diff --name-only main...HEAD` = `approaches/a7_reseau/**` + `reports/A7.{md,json}` uniquement ; `git status --short` vide ; dépôt principal propre.

## Commandes exécutées + sorties clés
```
cd /d/OROCHI/.worktrees/a7_reseau
PY313="C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe"
"$PY313" -m pytest approaches/a7_reseau/tests -q
  -> 21 passed
"$PY313" -m approaches.a7_reseau.run --out <scratch>/A7_review.json
  -> [A7-E01] gcn k=5  continuous sharpe=-0.600 t=-1.43 dsr=0.002 maxdd=0.924 x2=-0.852 turn=0.517
  -> [A7-E02] mlp k=5  continuous sharpe=-0.551 t=-1.32 dsr=0.005 maxdd=0.916 x2=-0.818 turn=0.538
  -> [A7-E03] gcn k=10 continuous sharpe=-0.652 t=-1.56 dsr=0.001 maxdd=0.940 x2=-0.860 turn=0.440
  -> [A7-E04] gcn k=5  top        sharpe=-0.438 t=-1.05 dsr=0.016 maxdd=0.773 x2=-0.816 turn=0.596
  -> verdict=NO-GO n_trials=4 (67.0 s, CUDA)
comparaison JSON : identique à reports/A7.json champ pour champ (hors elapsed_s)
verify_chain / count_trials : True / 4
probe causalité panel réel : X, C, mask, symboles identiques jusqu'au 2021-05-31
```
(Rejeu écrit dans le dossier scratch pour ne pas modifier `reports/A7.json`.)

## Recommandation
**merge** — NO-GO correctement pré-enregistré, reproductible et sans look-ahead ; les 3 points mineurs sont de la documentation/des références de seuils et ne changent pas le verdict.

## Points non vérifiés
- Absence d'un run d'évaluation avant le pré-enregistrement : impossible à prouver a posteriori (horodatages et ordre des commits cohérents, pas de journal d'audit externe).
- Chiffres du diagnostic (IC quotidiennes 0.023/0.030, rendements annuels, corr(score, vol_30)) non recalculés ; seules les métriques de tête et les 4 essais l'ont été.
- Les lignes hold-out sont chargées en mémoire par `PanelStore.read_panel` avant troncature (pattern prescrit par COMMON ; aucune feature/label/évaluation ne les utilise).
- `elapsed_s` varie au rejeu (80.0 → 67.0) ; seules les métriques sont déterministes.
