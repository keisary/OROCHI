# A5 « Le Monde » — Revue (orchestrateur, faute de reviewer subagent — crédits provider épuisés)

Branche `approach/a5_monde` (HEAD `f39ea37`), worktree `D:/OROCHI/.worktrees/a5_monde`.
Références : `docs/briefs/COMMON.md`, `docs/briefs/A5.md`.

## Verdict concordant : OUI — NO-GO (n_trials = 6)

E03 (augmenté, requis pour GO) : Sharpe 0.068, t 0.16, DSR 0.131, maxDD 0.817, ×2 −0.533.
E02 (réel pur, référence interne) : 0.158. L'augmentation dégrade le modèle dans les deux
paires (E03 < E02 ; E06 −0.444 < E05 −0.195). 7 portes sur 8 échouent (seul `bat_random_5_5`
passe) → NO-GO conforme aux seuils.

## Findings (revue orchestrateur)

### Bloquant / majeur
- Aucun. Look-ahead : features et lissage causaux (score lissé 5 j décalé), générateur
  ré-entraîné par fold sur la fenêtre train seule, `w_t` appliqué à t→t+1 ; hold-out tronqué
  à `ts <= 2026-05-31` avant features/labels/splits.

### Mineur
1. **Références S0 périmées (corrigé dans le commit de revue)** : `run.py::THRESHOLDS` portait
   `tsmom_30_sharpe = 0.8003` et `random_5_5_sharpe = −0.880` (S0 complet incluant le hold-out)
   au lieu du S0 dev (0.7405 / 1.77 ; −0.239). Corrigé dans `run.py`, `results/a5_results.json`
   et `REPORT.md` ; les booléens de checks sont inchangés (0.068 < 0.741 et > −0.239), le
   verdict ne bouge pas.
2. **WGAN-GP non déterministe** : un rejeu de `run.py` reproduit exactement toutes les métriques
   (E01–E06, stress) mais les stats internes WGAN de `results/a5_results.json` varient au
   4e décimale (kurt 2.8348 → 2.8351, xcorr 0.80333 → ~0.8032) — bruit GPU ; sans effet sur
   le rapport (valeurs arrondies identiques).
3. **Pré-enregistrement auto-attesté** : 6 entrées A5-E01..E06, chaîne SHA-256 valide
   (`verify_chain=True`, `count_trials=6`), horodatage antérieur au commit de résultats mais
   pas d'ancrage externe.
4. Le rapport cite une « référence max(0.80, 0.741) = 0.80 » : remplacé par la référence dev
   (0.741 / t 1.77) dans le commit de revue.

## Vérifications exécutées

```
cd /d/OROCHI/.worktrees/a5_monde
PY313="C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe"
"$PY313" -m pytest approaches/a5_monde/tests -q          → 24 passed
"$PY313" -c "verify_chain(...), count_trials(...)"      → True, 6
"$PY313" -m approaches.a5_monde.run --out $SCRATCH/A5_review.json   (6 min)
  → verdict NO-GO ; sharpe 0.06844537407225304, t 0.16362694470917674,
    dsr 0.13118725459053343, maxDD 0.8174812044637844, x2 −0.5325753189439261,
    turnover 1.1359959438013545, n_trials 6 — IDENTIQUES à reports/A5.json
git diff --name-only main...HEAD → approaches/a5_monde/** + reports/A5.{json,md} uniquement
```

## Recommandation : merge

0 bloquant, 0 majeur ; verdict NO-GO reproductible (rejeu 6 min identique) ; 24 tests verts ;
correction S0 dev inclus dans le commit `A5: alignement S0 dev + REVIEW (orchestrateur)`.

## Points non vérifiés

- Antériorité du pré-enregistrement hors mtimes/commits (pas de preuve externe).
- Qualité de l'entraînement DDPM/WGAN au-delà de la fenêtre E01 (non rejoué hors run complet).
