# A1 « Le Classeur » — Revue indépendante (reviewer)

**Verdict concordant : OUI — NO-GO.** `n_trials = 4`, meilleur essai pré-enregistré A1-E03
(MLP h=7, déciles) : Sharpe 0.992, t 2.37, DSR 0.912, maxDD 0.519, Sharpe ×2 0.468.
L'essai primaire A1-E01 (LightGBM h=1) échoue aussi (Sharpe 0.744). Aucun essai ne passe
tous les seuils COMMON (DSR, maxDD, ×2 non satisfaits pour le meilleur).

## Findings

### Bloquant
- Aucun.

### Majeur
- **Référence baseline S0 obsolète et non conforme à COMMON.md.** `src/pipeline.py`
  (`THRESHOLDS`: `tsmom_30_sharpe = 0.80`, `random_5_5_sharpe = -0.88`) et `REPORT.md`
  (l. 13, 50, 59, 62 : tsmom_30 0.80 / t 2.00, random −0.88) reprennent le
  `reports/S0-baselines.md` du worktree, issu de la base 5e1e132 : panel jusqu'au
  2026-12-21, OOS 2290 j, donc **calculé en incluant le hold-out**. COMMON.md (main,
  mis à jour à 01:58:33Z, avant le pré-enregistrement de 02:01:27Z) donne le S0 dev
  ≤ 2026-05-31 : tsmom_30 0.741 / t 1.77, random_5_5 −0.239. Impact : le verdict global
  est inchangé (0.992 > 0.80 et > 0.741 ; > −0.88 et > −0.24), mais pour E01 (0.7438)
  `bat tsmom_30` passerait de NON à OUI marginal (5 → 4 seuils ratés, toujours NO-GO).

### Mineur
- `run.py` pré-enregistre automatiquement les essais absents au moment du run : si
  `trials.jsonl` était vide, une chaîne horodatée au replay serait créée. Ici les 4 entrées
  existent (dates 02:01:27–28Z < commit résultats 25b98c9 à 02:21:22Z), chaîne valide.
- Le commit de résultats 25b98c9 modifie `src/pipeline.py` (ajout de `model/h/weight_mode`
  aux 4 essais) ; valeurs conformes au pré-enregistré, mais configs éditées au commit résultats.
- REPORT « 59 % du brut en frais + funding » vaut pour E01 (58.6 %) ; E03 = 40.8 %.
- « ConvergenceWarning sur la majorité des folds » : warnings émis au replay, non quantifiés.

## Vérifications exécutées
- `"$PY" -m pytest approaches/a1_classeur/tests -q` → **15 passed in 4.60s** (exit 0) ;
  inclut perturbation du futur, décalage 1 bar → scores/poids changent, splits purgés,
  rangs par date, poids dollar-neutres.
- `verify_chain(".../trials.jsonl")` → **True** ; `count_trials` → **4** ; E01–E04 datés
  2026-12-22T02:01:27–28Z ; 1er commit 1364b47 02:01:57Z, résultats 25b98c9 02:21:22Z.
- Replay `"$PY" -m approaches.a1_classeur.run --out reports/A1.json` (4 min 51 s) →
  `n_trials=4`, 402 447 lignes, 2458 dates, OOS 2086 j, X=(108944, 20), max date
  2026-05-31 ; sorties identiques à REPORT/README : E01 0.744/1.78/0.764/0.749/0.274,
  E02 0.122/0.29/0.224/0.847/−0.171, E03 0.992/2.37/0.912/0.519/0.468,
  E04 0.324/0.78/0.393/0.604/0.024 ; `verdict=NO-GO (best=A1-E03), primaire=NO-GO`.
- SHA-256 de `reports/A1.json`, `results.json`, `trials.jsonl` **identiques avant/après**
  replay ; `git status --short` vide après replay.
- Chiffres REPORT.md vs `reports/A1.json` : concordants aux arrondis (0.992/2.3715/0.9121/
  0.519/0.4684/1.0985 ; n_oos_days 2086 ; oos 2020-09-14 → 2026-05-31).
- Allowlist : `git diff --name-only main...HEAD` = uniquement `approaches/a1_classeur/**`
  et `reports/A1.json`, `reports/A1.md`.
- Look-ahead : features ≤ t ; label `fwd_ret_h` seulement en train ; embargo 7 ≥ h=7
  (dernier label train tr_e−1 lit close[tr_e+6], test dès tr_e+7) ; imputation/scaler
  ajustés sur le train du fold ; poids w_t fixés à t et appliqués à t→t+1 (`engine.py`) ;
  hold-out filtré avant features/labels.
- Protocole : `eligibility` identique à `tools/run_baselines.py` (rolling 30 médian, top 50,
  hist ≥ 30 ; 44.3 noms/j moyen) ; `CostModel(5,1)` + funding ; `purged_splits(365,90,7)` ;
  `summarize_metrics(..., n_trials=4)`.
- `diagnostics.json` cohérent (brut − frais − funding = net) et identique aux résultats
  pour Sharpe/t/maxDD/turnover/×2 des deux configs.

## Recommandation
**Corriger d'abord** (majeur non bloquant, sans réentraînement) : aligner `THRESHOLDS`,
`REPORT.md`, `README.md` sur le S0 dev COMMON (0.741/1.77, −0.239) — ou fusionner le S0
dev actualisé dans le worktree — puis régénérer `reports/A1.json` (check E01
`bat_tsmom_30` seul modifié) et le tableau. Verdict NO-GO robuste et reproductible.

## Points non vérifiés
- Décomposition brute/frais/funding non recalculée indépendamment depuis les scores en
  cache (parquet ignoré, non rejoué) ; cohérence arithmétique nette vérifiée seulement.
- Impossible de prouver par le dépôt qu'aucun run exploratoire n'a précédé 02:01:27Z
  (seuls les horodatages trials/commits en témoignent).
