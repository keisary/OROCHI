# A3 — Le Trend (Deep Momentum Network) — REVIEW indépendant

Branche `approach/a3_trend` (HEAD `84ddcd6`), worktree `D:/OROCHI/.worktrees/a3_trend`.
Références : `docs/briefs/COMMON.md` et `docs/briefs/A3.md` (version main).

## Verdict concordant : OUI — NO-GO (n_trials = 2)

Conforme aux seuils : 6 seuils sur 7 échouent (Sharpe 0.548 < 0.8 ; t 1.31 < 2 ; DSR 0.788 < 0.95
à n_trials=2 ; maxDD 0.453 > 0.25 ; Sharpe ×2 0.073 < 0.8 ; 0.548 < tsmom_30 recalculé 0.741).
Seul « bat random_5_5 » passe → GO ssi tous passent → NO-GO.

## Findings

### Bloquants (0) — aucun
### Majeurs (0) — aucun

### Mineurs (3)
1. **Allowlist** : `approaches/__init__.py` (1 ligne) créé hors de `approaches/a3_trend/**`
   (commit `61b5114`). Sans effet fonctionnel ni scientifique ; à nettoyer/tolérer par l'orchestrateur.
2. **Seuils codés en dur** : `run.py` compare à `0.80` (tsmom_30) et `-0.88` (random_5_5, brief
   ancien du worktree) alors que la réf recalculée sur l'OOS dev est 0.741 (COMMON main : 0.74 ;
   random_5_5 : −0.24). Verdict inchangé : 0.548 < 0.741 et > −0.24.
3. **Symboles sans 60 j d'historique** : non scorés (score 0) mais le centrage transversal leur
   attribue un poids non nul (~2.4 % des couples éligibles en OOS ; REPORT écrit « 1-2 % ... exclus
   du scoring »). Cohérent train/test, impact marginal ; formulation du REPORT imprécise.

## Points vérifiés

- **Look-ahead** : 5 features causales uniquement (ret 1 j, vol 20 j, z rolling 30/20 j, z transverse
  même date ; aucune stat globale) ; `fwd[t] = close[t+1]/close[t]−1` ; label de fin de train =
  `close[tre]`, test à `tre+7` → purge effective ; probe sur données réelles (tout perturbé ×2/×5
  après 2025-01-01) : `max|ΔX| = 0` avant le cut ; `fwd` dernière ligne = 0 (pas de lecture du 2026-06-01).
- **Pré-enregistrement** : `verify_chain` = True, `count_trials` = 2 ; mtimes : prereg E01 02:02:27Z
  < résultat E01 02:06:34 < prereg E02 02:07:40 < résultat E02 02:10:28 < `reports/A3.json` 02:12:22
  (re-run E01 à n_trials=2, identique à `A3-E01.json` hors `n_trials`/`dsr`/`elapsed_sec`). E02
  adaptatif après E01 : divulgué et compté dans n_trials.
- **Protocole** : `eligibility` identique à `tools/run_baselines.py` (médiane 30 j, rank ≤ 50,
  hist ≥ 30, |w|_1=1) ; coûts `CostModel` 6 bps + funding via `run_panel_backtest` ; walk-forward
  purgé 365/90/7 (24 folds, OOS 2 086 j, 2020-09-14 → 2026-05-31) ; panel dev 402 447 lignes,
  500 symboles, 2 458 dates, max 2026-05-31 ; hold-out non lu.
- **Chiffres** : REPORT.md = `reports/A3.json` intégralement (E01, E02, stress ×1.5/×2, réf tsmom
  0.741/1.77, brut ≈1.02, DSR n=1 = 0.907 recoupé dans `results/A3-E01.json`).
- **Tests** : 13 verts (causalité, no-lookahead décalage 1 bar, repro seed, |w|_1=1 et somme nulle,
  perte vs numpy).
- **Repro** : rejeu complet GPU → JSON identique champ pour champ à `reports/A3.json` (hors `elapsed_sec`).

## Commandes exécutées et sorties clés

```
cd /d/OROCHI/.worktrees/a3_trend
PY313="C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe"
"$PY313" -m pytest approaches/a3_trend/tests -q
→ 13 passed
"$PY313" -m approaches.a3_trend.run --out $SCRATCH/A3_review.json
→ NO-GO n_trials=2 sharpe_oos=0.5476704406585452 t=1.3092724 dsr=0.7875775
  max_dd=0.4530231 sharpe_x2=0.0731928 turnover=0.5394555 (92.6 s, GPU)
→ diff vs reports/A3.json : {} hors elapsed_sec
```
(Sortie écrite dans `$SCRATCH` pour ne pas modifier `reports/A3.json` suivi.)

## Recommandation : **merge**

Aucun bloquant ni majeur ; verdict NO-GO conforme, reproductible exactement, archive propre.

## Points non vérifiés

- E02 non rejoué (JSON contrôlé contre REPORT/tableau, pas ré-exécuté).
- Accès au hold-out hors code non auditable (aucun checkpoint/log dans le worktree ; troncature
  vérifiée dans `load_dev_panel` et par la date max 2026-05-31).
- Repro bit-à-bit dépendante du GPU/CUDA (exacte sur la 1660 Ti ici) ; mode `--cpu` non testé.
