# REVIEW — A2 « Le Porteur » (reviewer indépendant)

**Verdict concordant : OUI — NO-GO.** 0 bloquant, 1 majeur, 2 mineurs.
Revue de `approach/a2_porteur` @ `2c9f79f` (worktree `D:/OROCHI/.worktrees/a2_porteur`,
coupé à `5e1e132` ; `main` contient depuis `006595d` un S0 dev-only et des briefs actualisés).

## Findings

### Bloquant
- Aucun : pas de look-ahead dans le signal, pré-enregistrement valide avant les runs,
  protocole respecté, hold-out absent des évaluations, verdict conforme aux seuils.

### Majeur
- **S0 / seuils non alignés sur le brief de référence (main `006595d`).** `src/evaluate.py`
  code `TSMOM_SHARPE=0.80`, `TSMOM_T=2.00`, `RANDOM_SHARPE=−0.88`, et `REPORT.md` cite
  « tsmom_30 (0.80 / 2.00), random_5_5 (−0.88), S0 carry_7 = 0.243 » : ce sont les valeurs
  du `reports/S0-baselines.md` du worktree (2019-09-08→2026-12-21, 2662 j, 517 symboles,
  **hold-out inclus**), pas du S0 dev-only de main/COMMON (tsmom_30 0.741 / 1.77,
  random_5_5 −0.239, carry_7 0.248, 2086 j). Cause : branche coupée à `5e1e132` (01:47),
  avant `006595d` (01:58) ; briefs et S0 du worktree périmés. **Impact verdict : nul**
  (E08 à 1.068 / 2.55 bat aussi 0.741 / 1.77 et échoue de toute façon sur DSR et maxDD).
  Correction : aligner constantes et citations sur main, ne pas citer un S0 contenant des
  chiffres post-2026-05-31.

### Mineur
- **Tableaux Markdown cassés** : lignes A2-E05 (`seuil |z| > 1`) et A2-E11 (`|f| > 0.3 %/j`)
  de `REPORT.md` / `reports/A2.md` — pipes non échappés, colonnes décalées.
- **Autocorrélation annoncée « ~0.70 »** non reproduite : médiane lag-1 par série 0.598
  (moyenne 0.581) sur le funding brut, 0.963 sur le lissé 7 j. Sens du diagnostic juste,
  chiffre approximatif.

## Vérifications exécutées (cd worktree ; PY = python-3.14.9 Hermes)

```bash
"$PY" -m pytest approaches/a2_porteur/tests -q
# ....................  exit 0  (20 tests : 11+3+3+3)
"$PY" -m approaches.a2_porteur.run --out reports/A2.json
# A2 — NO-GO | champion A2-E08 | n_trials=14 | OOS 2086 j | PBO=0.2381
# git diff reports/A2.json == vide  -> sortie rejouée IDENTIQUE
```

| contrôle | résultat |
|---|---|
| tests | **20 passed**, exit 0 |
| rejeu run | NO-GO, E08 1.068 / t 2.55 / DSR 0.788 / maxDD 0.520 ; JSON identique |
| chaîne pré-enreg. | `verify_chain` **True** ; 14 entrées A2-E01..E14 ; dernier hash = `last_hash` |
| ordre | commits : code `b715364` → prereg `3566f95` 02:09:02 → éval `07c735c` 02:19:17 ; `run.py` refuse sans chaîne valide |
| REPORT = JSON | 14/14 lignes, 0 écart (tol. 5e-4 / 5e-3) ; total +353 %, x1.5 0.964, PBO 0.238 ✔ |
| DEV / hold-out | 2458 dates, 500 symboles, dernière 2026-05-31 ; OOS 2086 j (2020-09-14→2026-05-31) ; aucune métrique post-cutoff (seule chaîne `2026-06-01` = libellé `holdout_excluded`) ✔ |
| univers | `eligibility` identique à `run_baselines.py` ; OOS moyenne 49.7 noms/j, min 34 ✔ |
| look-ahead | `shift(lag).rolling(window).mean()` → funding ≤ t−1 ; test unitaire + choc réel (funding BTCUSDT 2020-12-23) : poids ≤ t identiques, t+1 changés ✔ |
| signe / normalisation | low funding → long : E[w] si z<0 = +0.032, E[w] si z>0 = −0.012, corr(w,z) = −0.646 ; Σw=0, Σabs(w)=1 ✔ |
| funding | `crypto_1d.funding` == `funding_1d.funding_rate` (max diff 0.0) ; max abs(f) 38.46 %/j ; 4.08 % des paires univers > 0.3 %/j ✔ ; funding_w 2456 lignes (2 premiers jours sans funding, poids 0 hors OOS, sans impact) |
| verdict | E08 : Sharpe ✔, t ✔, x2 0.860 ✔, bat tsmom ✔, **DSR 0.788 < 0.95 ✘, maxDD 0.520 ≥ 0.25 ✘** → 0/14 pass → NO-GO ✔ |
| diagnostic f_{t+1} | refacturation `funding.shift(-1)` intra-dev : **Sharpe 0.9326 / t 2.2296 / maxDD 0.5373** (DSR 0.686) → toujours NO-GO : **reproduit** ; point correctement discuté (moteur `w_t·f_t`, économie `f_{t+1}`, funding autocorrélé) ✔ |
| allowlist | diff vs merge-base : uniquement `approaches/a2_porteur/**`, `reports/A2.json`, `reports/A2.md` ; dépôt principal propre ✔ |

## Recommandation
**Corriger d'abord** (léger, sans ré-évaluation) : aligner `src/evaluate.py` et `REPORT.md`
sur le S0 dev-only de main, échapper les pipes E05/E11, régénérer `reports/A2.json`
(valeurs inchangées attendues), puis merger. Le verdict **NO-GO est solide et reproductible** :
aucune variante ne passe, la meilleure échoue au DSR et au maxDD, et le biais de convention
de funding (qui favorise le backtest) ne suffit pas à en faire une stratégie viable.

## Points non vérifiés
- Antériorité du pré-enregistrement : établie par l'ordre et les dates des commits et le
  format de la chaîne, pas par un horodatage externe.
- `run.py --store <autre>` et `preregister.py` sur fichier absent : code lu, non rejoués.
- Méthode exacte derrière le « ~0.70 » d'autocorrélation (non précisée dans le rapport).
