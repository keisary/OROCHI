# A9 — Revue indépendante (reviewer)

## Verdict
- Verdict annoncé : **NO-GO** — **concordant : OUI** ; **recommandation : MERGE**.
- `n_trials = 4` (chaîne valide). Primaire **A9-E01** : Sharpe OOS **0.443**, t **1.060**,
  DSR **0.503**, maxDD **0.830**, Sharpe ×2 **0.432**, turnover **0.030**.
  Aucun seuil COMMON atteint → NO-GO correct.

## Findings

### Bloquants
- Aucun.

### Majeurs
- Aucun.

### Mineurs
1. **Référence `tsmom_30` incohérente** : REPORT et `passes_all_thresholds` (défauts
   0.80 / t 2.00 = S0 panneau complet) vs COMMON 0.74 / 1.77 et le recalcul du rapport
   (0.741 / 1.770). Plus strict → aucun impact sur le verdict.
2. `passes_all_thresholds` ne teste pas explicitement « bat random_5_5 » ; satisfait
   de fait (0.443 > −0.239).
3. Arrondi : Sharpe 2020 annoncé 1.48, recalculé 1.47 (109 j) ; autres chiffres
   annexes reproduits (53 % long, 36 changements, corr 0.69 avec `equal_weight`).

## Vérifications effectuées
- **Look-ahead** : features FNG `shift(1)` ; contrôle empirique : feature 2020-09-14 =
  FNG 2020-09-13 (38) ≠ 2020-09-14 (39). News J → barre J+1. Moteur : `w_t` →
  rendement t→t+1 ; `closes` tronqué donc dernier jour = 0. E04 : train jusqu'à
  `tr_end-2` (label close `tr_end-1`), embargo 7 j. 4 tests dédiés (dont décalage
  1 bar = poids changés).
- **Pré-enregistrement** : `verify_chain=True`, 4 entrées (E01 primaire + E02-E04),
  `date_utc 02:11:57Z`, mtime trials 02:13 < run 02:16 ; commits `784fe8b` code →
  `9bd5a5f` trials → `d2b5644` run → `1fb504d` rapport.
- **Protocole** : `truncate_dev ≤ 2026-05-31` avant features/labels/splits ;
  `eligibility` identique à `tools/run_baselines.py` (top-50 médiane 30 j, hist ≥ 30,
  `|w|=1`) ; coûts `CostModel(5,1)` + funding ; walk-forward purgé 365/90/7 ;
  OOS dev 2086 j du 2020-09-14 au 2026-05-31 (2458 dates).
- **Hold-out** : jamais lu ; CSV FNG arrêté au 2026-05-31, comparé à l'API live
  alternative.me : 3038/3038 valeurs identiques (live jusqu'au 2026-12-22, non stocké).
- **Honnêteté exploratoire** : REPORT/README disent FNG global ≠ news actif-par-actif,
  pipeline news testé sur fixtures seulement, GDELT/RSS recouvrent le hold-out ;
  « 3 raisons de ne pas croire » présentes. Conforme au brief.
- **Chiffres** : REPORT.md = `reports/A9.json` champ par champ ; `reports/A9.md`
  identique à REPORT.md.
- **Tests** : 18 passed (≥ 5 ; horodatage strict, mapping ticker→symbole, score borné,
  no-lookahead, agrégation journalière).
- **Allowlist** : 18 fichiers vs `main`, tous sous `approaches/a9_lecteur/**` ou
  `reports/A9.{md,json}` ; rien dans `socle/**`, `docs/**`, `tools/**`.

## Commandes exécutées
```
cd /d/OROCHI/.worktrees/a9_lecteur
PY="C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe"
"$PY" -m pytest approaches/a9_lecteur/tests -q      # 18 passed
"$PY" approaches/a9_lecteur/run.py --out <scratch>/A9_review.json
  # NO-GO n_trials=4 OOS=2086 j ; E01 0.443/1.060/0.503/0.830/0.432/0.030
  # diff JSON rejoué vs reports/A9.json : 0 écart
verify_chain(trials.jsonl) -> True, count=4
CSV FNG vs API alternative.me -> overlap 3038, mismatches 0
```

## Points non vérifiés
- Accès réseau annoncés (GDELT rate-limit, RSS CoinTelegraph/CoinDesk, CoinGecko)
  non archivés/loggés → non auditables hors ligne.
- Antériorité du pré-enregistrement établie par l'ordre des commits et mtimes, pas
  par preuve externe horodatée.
- Pipeline news (`src/news.py`) testé sur fixtures seulement, non évalué
  économiquement (assumé et documenté).
