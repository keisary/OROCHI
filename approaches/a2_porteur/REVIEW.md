# REVIEW — A2 « Le Porteur » (deep v2, reviewer indépendant)

**Verdict concordant : OUI — GO.** 0 bloquant, 1 majeur, 5 mineurs.
Revue de `deep/a2` (worktree `D:/OROCHI/.worktrees/a2_deep`, @`068f876`), 40 essais, champion A2-E38.

## Findings

### Bloquant
- Aucun : look-ahead écarté, chaîne valide, pré-enregistrement antérieur aux runs, hold-out absent
  des évaluations, verdict conforme à tous les seuils d'OBJECTIVE.md, rejeu identique au bit.

### Majeur
- **Biais séquentiel du batch 3 (E33–E40).** Le batch est construit après lecture de l'OOS de E19
  (1.678 / DSR 0.971 / DD 0.2508) : ses 8 configs sont des raffinements autour du meilleur de 16
  essais, et les 5 passantes comme le champion en sortent ; la primaire pré-enregistrée E33 (VT 15 %)
  échoue (DSR 0.922). Le DSR(n=114)=0.9761 et le PBO 0.405 pénalisent le nombre d'essais mais
  supposent un ensemble fixé d'avance ; le nested honnête (E31/E32) rend 1.01–1.36 avec DD ≈0.53
  (échec). Le critère OBJECTIVE (DSR ≥ 0.95 au n_trials TOTAL cumulé) est formellement tenu → non
  bloquant, mais l'attente réaliste du hold-out est ~1.0–1.9, pas « 1.89 acquis ». Builder qui l'a
  lui-même écrit dans « 3 raisons de ne pas croire » (point 1).

### Mineur
- `REPORT.md` l.99 « PBO (32 essais deep) = 0.405 » : il y a **26** essais deep (E15–E40) et le PBO
  est calculé sur 26 colonnes (0.4048 ; 0.337 si on retire les 2 nested). Libellé à corriger.
- `date_utc` de `trials.jsonl` codées en dur dans `preregister_v2.py` / `_v3.py` (ex. `03:35:00Z`),
  soit 11 min **après** le commit qui les contient (`9dbdd4d`, 03:23:53) → l'antériorité ne repose
  que sur l'ordre des commits, pas sur l'horodatage déclaré.
- À n_trials=114, E36 tombe à DSR 0.932 (< 0.95) : famille passante 4/5 (E35 .978, E37 .977,
  E38 .976, E39 .953). Le critère « ≥ 3 variantes » tient ; E38 reste champion.
- `reports/A2.json` → `champion_diagnostics.max_abs_weight = 0.5` : maximum sur toute la période
  (2020-04-04, hors OOS, 4 noms actifs) ; en OOS max |w| = 0.209 (p99 des max quotidiens 0.151).
  Le REPORT cite bien 0.209 ; le JSON prête à confusion.
- Variantes à vol targeting (E33/E36) : les 2 premières lignes de poids sont NaN (outer-join 2456
  lignes de poids / 2458 d'échelle), remplies à 0 par `evaluate_variant` — pré-OOS, effet nul.

## Vérifications exécutées (cd worktree ; PY = python-3.14.9 Hermes)

```bash
"$PY" -m pytest approaches/a2_porteur/tests -q                        # 32 passed, exit 0
"$PY" -m approaches.a2_porteur.run --out "$TMPDIR/A2_review.json"     # 2 min 59
```

| contrôle | résultat |
|---|---|
| rejeu | **identique au bit** : 40/40 essais, écart max 0.0 sur Sharpe/t/DSR/DD/×2/turnover ; E38 **1.8916 / 4.5220 / 0.9912 / 0.1936 / 1.5234 / 0.2934** ; PBO 0.40476 ; GO, 5 passantes/26 |
| chaîne | `verify_chain` True, `count_trials` 40 (14 v0 + 26 deep), E01..E40, `last_hash` cohérent ; commits : prereg batch 2 `4022eb6` 02:58:11 → batch 3 `9dbdd4d` 03:23:53 (+ fix band `f60154e`) → résultats `068f876` 07:41 |
| convention | `billed[t] == funding[t+1]` exactement (≠ `funding[t]`) ; moteur : `w_t` × `close[t+1]/close[t]−1`, funding `w_t·f_{t+1}`, frais sur `|w_t−w_{t-1}|` ✔ |
| lag 0 | `f_t` = somme des fixings 00/08/16 UTC du jour t (dernier connu 7 h avant la clôture) → causal ; `rolling(7, min_periods=7)` perd 6 lignes en tête, hors OOS |
| choc futur | T=2024-06-01, prix ×1.7+bruit, funding ×2.5+bruit, volume ×20 → **max\|Δw\| = 0.000e+00 avant T** (E38, E36, E35, E19, E33, E37, E25) ; Δ à T de 5e-5 à 2.5e-2 ; contrôle négatif (choc passé) : 0.116 à T ✔ |
| min_age/invvol/band/VT | `listing_age`=cumsum(notna), `realized_vol(30)` incl. t, hystérésis sur `prev`, VT `rv.rolling(30).std().shift(1)` → causals (code + choc réel) ✔ |
| DSR cumulé | `deflated_sharpe_ratio(r_OOS_E38, 114)` = **0.9761** (n=40 : 0.9912 ; n=26 : 0.9946 ; n=120 : 0.9751) → ≥ 0.95 ✔ |
| seuils | Sharpe 1.892 ≥ 0.8 ✔ ; t 4.52 ≥ 2 ✔ ; DSR(114) .976 ✔ ; DD .194 < .25 ✔ ; ×2 1.523 ✔ ; bat 0.741 / −0.239 ✔ ; 3/3 sous-périodes (3.09 / 0.46 / 1.93) ✔ ; turnover .293 ✔ ; 5 variantes ≥ 3 ✔ ; reproductible ✔ |
| DEV/hold-out | panel 2458 dates, 500 symboles, max `2026-05-31` ; OOS 2086 j (2020-09-14→2026-05-31) ; aucune date > cutoff (seuls libellés `holdout_excluded`) ; allowlist respectée (`approaches/a2_porteur/**`, `reports/A2*.json`) ; `git status` vide ✔ |
| PBO | recalculé : 0.4048 sur 26 colonnes deep (nested incl.), 0.337 sur 24 hors nested |

## Recommandation
**Merge.** Rien de bloquant : le GO est conforme aux seuils et reproductible au bit, le look-ahead est
écarté par choc futur. Réserves à porter à l'ouverture du hold-out : (1) le 1.89 est OOS-sélectionné
(biais séquentiel, PBO 0.405) — attendre plutôt 1.0–1.4 ; (2) concentration max |w| 0.209 et
survivance des 500 symboles ; (3) corriger le libellé PBO (26, pas 32) au passage.

## Points non vérifiés
- n_trials cumulé 114 : 47 v0 (registry) + 26 A2 deep sont dans le worktree ; les 36 SYS + 5 A1 deep
  sont repris de l'orchestrateur — le DSR(114)=0.9761 se reproduit exactement.
- `analyze.py` (bootstrap, LOO, winsor funding) non rejoué : valeurs lues dans `A2.robustness.json`.
- Nested E31/E32 rejoués via `run.py` seulement (1.014 / 1.355 conformes) ; pas d'audit ligne à ligne.
- Antériorité matérielle du pré-enregistrement non vérifiable (horodatages déclarés, cf. mineur 2).
