# DUKA1H — CHECKPOINT

## Étape 1-2 : LIT + PREREGISTRATION + trials (2026-12-23)
`LIT.md` (8 réf.), `PREREGISTRATION.md`, `trials.jsonl` (23 essais, chaîne valide ; cumul 162).
Commit `DUKA1H: LIT + PREREGISTRATION + 23 essais pre-enregistres`.

## Étape 3 : code + tests (2026-12-23)
- `src/` : config, data (DEV tronqué, nettoyage, spread proxy DEV), sessions (fenêtres locales,
  masques overnight/intraday/exit), costs, weights (moteur deux couches gap+corps), risk
  (vol targeting EWMA causal), evaluate (agrégation jour UTC, métriques, nested WF), diagnostics,
  experiments. `run.py` : ~28 s.
- `tests/` : 18 tests verts dont 4 no-lookahead (perturbation des prix futurs → poids passés
  inchangés ; `daily_close` ne lit rien après 22:00 UTC ; Gao n'utilise que la 1re heure).
- Deux bugs corrigés avant tout résultat retenu : (a) `daily_close` incluait la barre 23:00
  (look-ahead 2 h → TSMOM FX 24 h affichait un faux Sharpe 2,13) ; (b) le moteur close-to-close
  ratait le gap d'ouverture quand la 1re barre de séance est à 09:00 ET → moteur deux couches.
- Erratum pré-enregistrement : univers FX 53 → 47 paires (les paires crypto 6 lettres et
  XAUUSD/XAGUSD étaient comptées comme FX) ; documenté dans `PREREGISTRATION.md`.

## Étape 4 : évaluation DEV (2026-12-23)
23 essais évalués, DEV seule. **VERDICT NO-GO** (n_trials total = 162).
- Candidat E05 (overnight US expo 0,5) : Sharpe net −0,037, t −0,11, DSR 0,003, maxDD 0,238,
  ×2 −0,530, turnover 0,684 ; brut 0,455. Échoue 5 seuils / 6.
- Meilleur essai non-baseline : E09 (overnight + SMA200) 0,176 (brut 0,752, maxDD 0,126,
  2/3 sous-périodes, turnover 0,538). Baseline E01 buy&hold USA500 : 0,536.
- Décomposition brute : overnight indices 6,1-18,7 %/an (Sharpe 0,43-0,92), intraday négatif
  sur 7/14 indices ; coûts AR 6,2-21,6 %/an → la prime est absorbée.
- Gao 1h : corr ≈ −0,09 ; sessions FX, TSMOM 1-120 h, XSMOM : bruts ≈ 0 ou négatifs.

## Décision / prochaine étape
Chantier clos : non concluant, rapport `REPORT.md`, `reports/DUKA1H.json`, `reports/DUKA1H.md`.
Briques pour le composite : décomposition overnight/intraday, filtre SMA200 sur l'overnight,
reversal conditionnel, gap week-end FX. Hold-out 2021-2026 intact.
