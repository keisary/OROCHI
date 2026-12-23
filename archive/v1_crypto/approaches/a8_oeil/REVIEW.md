# A8 « L'Œil » — REVIEW indépendant

**Verdict concordant : OUI** — NO-GO confirmé (Sharpe OOS 0.166 < 0.8 ; t 0.23 < 2 ; DSR 0.099 < 0.95 ; Sharpe x2 −0.108 ; maxDD 0.183 seul seuil absolu OK ; bat `tsmom_30` même période 0.039 et `random_5_5` −0.058).
**Findings bloquants : 0** — **Recommandation : merge** (corrections de suivi non bloquantes ci-dessous ; le verdict NO-GO n'est pas affecté).

## Findings

### Bloquant
- Aucun. Pas de look-ahead détecté : features du jour d calculées sur les barres 5 m de d uniquement (fenêtres glissantes ≤ d, z-scores temporels `shift(1)`), signal à la clôture de d → poids w_d appliqués par le moteur au rendement d→d+1 (`closes.pct_change().shift(-1)`). Alignement vérifié : close quotidien BTC 2023-06-01 = 26 805.3 = dernier close 5 m (barre 23:55), idem 2023-06-02 (27 227.8).

### Majeur
1. **`scripts/fetch_intraday.py` : défauts CLI contradictoires avec les données et le protocole.** Défauts : `--first-month 2024-06`, `--last-month 2026-05`, univers `2024-06-01→2025-05-31`. Or MANIFEST/REPORT : données 2023-06→2026-05, univers 2023-06-01→2024-05-31 (année train). Relancé sans arguments comme le suggère la ligne « Repro » du README, il re-sélectionnerait un autre panier (vérifié : le top30 2024-25 diffère des 30 stockés) **en utilisant des volumes de la période OOS** → look-ahead de sélection d'univers. Les données réellement évaluées sont propres : les 30 symboles stockés = exactement le top30 median quote_volume 2023-06-01→2024-05-31, 9 454 032 barres, dernière barre 2026-05-31 23:55 (MANIFEST cohérent avec REPORT). À corriger (défauts + docstring) sans invalider ce run.
2. **n_trials=9 sous-estime les essais réellement explorés.** Chaîne `trials.jsonl` valide (verify_chain=True, count=9), horodatée 2026-12-22T02:22:56Z, commitée (3150262, 02:24:17) avant le run/rapport (A8.json 02:28, commit 0959f94 02:29:38). Mais REPORT avoue ~30 configurations explorées sur l'année train pour choisir E04 primaire (`trials.jsonl` n'en enregistre que 9, toutes datées du même instant). DSR avec n_trials=9 optimiste au sens COMMON (« chaque essai = une entrée ») ; sans effet ici : DSR 0.099 et t 0.23 échouent même à n_trials=1.

### Mineur
1. **README = 10 lignes** (COMMON : 15-25) ; contenu présent mais hors format. REPORT = 109 lignes (≤ 150, OK), avec 3 raisons de ne pas croire.
2. **Rédaction REPORT** : « Un seul seuil passe (maxDD) » (l.17) contredit « échoue à tous les seuils de performance » (l.70-71). Diagnostic « année train 365 j : SR 3.09 » : recalcul 2023-06-01→2024-05-31 (366 j, année bissextile) = SR 3.13, +86.7 %, turnover 0.208, +17.7 bps/j ; l'écart 3.09/3.13 vient probablement de 365 lignes. Reste du diagnostic reproduit : décomposition OOS brut +2.46 / coûts −1.40 / funding −0.21 = +0.85 bps/j (σ ~98 bps) ; sous-périodes −0.18 / 0.63 ; ICs train range_4h −0.069 (t −4.9), trades_z −0.061 (t −5.1), cvd3_z +0.022 (t 1.8).
3. **E09 (LightGBM)** : hyperparamètres non consignés dans l'entrée pré-enregistrée (« LightGBM par fold » seulement) ; sans effet sur le verdict (Sharpe −0.331).
4. **Cache `daily_features.parquet`** chargé sans contrôle d'empreinte/version par `build_daily_panel`. Vérifié ici : cache identique au recalcul exact (`--no-cache`, 0 écart) et run identique ; risque latent seulement.

## Protocole vérifié
- Coûts : `CostModel(taker 5, slippage 1)` sur turnover `|Δw|`, stress ×1.5/×2 ; funding 1d facturé à w ; `summarize_metrics(..., n_trials=9)` (DSR).
- Walk-forward `purged_splits` 365/90/7 sur 1096 j (2023-06-01→2026-05-31) → OOS 724 j, 2024-06-07→2026-05-31, 9 folds (dernier fold 4 j) ; `ts <= 2026-05-31` partout ; intraday max 2026-05-31 23:55 ; hold-out 2026-06-01→2026-12-21 absent (aucune date > cutoff dans A8.json/sorties).
- Univers : règle identique à `tools/run_baselines.py` ; 30 symboles en overlap, éligibles OOS min 19 / médiane 22 par jour ; |w|=1, net 0, poids hors intraday = 0 ; concentration max |w| 0.242.
- Références même période : `tsmom_30` Sharpe 0.039 (t 0.06, turnover 0.200, total −24.3 %) et `random_5_5` −0.058 présents dans A8.json, même univers/masque.
- Chiffres REPORT.md = reports/A8.json (table des 9 essais, seuils, refs) : concordants à l'arrondi près.
- Allowlist : `git diff --name-status main..HEAD` = uniquement `approaches/a8_oeil/**` + `reports/A8.json` ; `git status --short` vide ; dépôt principal intact ; données dans `D:/OROCHI/data/intraday_a8/` (autorisé, hors git).

## Commandes exécutées et sorties clés
```
cd /d/OROCHI/.worktrees/a8_oeil
PY="C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe"
"$PY" -m pytest approaches/a8_oeil/tests -q
  -> 17 passed (dont test_no_lookahead_features, test_no_lookahead_weights_*,
     test_smooth_weights_causal_and_turnover, test_truncate_cutoff_blocks_holdout)
"$PY" approaches/a8_oeil/run.py --out <scratch>/A8_replay_cached.json
  -> NO-GO ; E04 sharpe=0.166 t=0.23 dsr=0.099 dd=0.183 turn=0.234 x2=-0.107
     tsmom_30 0.039 t=0.06 turn=0.200 ; random_5_5 -0.058 ; 0 diff vs reports/A8.json
"$PY" approaches/a8_oeil/run.py --no-cache --out <scratch>/A8_replay_nocache.json
  -> identique (22.7 s) ; 0 diff vs reports/A8.json
"$PY" -m approaches.a8_oeil.run --out <scratch>/A8_replay_m.json -> identique (14.5 s)
verify_chain(trials.jsonl)=True ; count_trials=9
Sondes : closes BTC daily 2023-06-01/02 = 26 805.3 / 27 227.8 = close 5m 23:55 ;
  9 454 032 barres, max 2026-05-31 23:55 ; 30 symboles stockés == top30 2023-06..2024-05 ;
  diagnostic E04/ICs reproduit (cf. majeur/mineur).
```

## Points non vérifiés
- Provenance réseau des archives Binance (pas de re-téléchargement ni de contrôle croisé ; alignement crypto_1d/intraday contrôlé sur BTC seul).
- Absence d'un run OOS antérieur au pré-enregistrement : non prouvable, seuls timestamps/git sont cohérents.
- Hyperparamètres E09 non figés dans trials.jsonl ; funding intraday (hors protocole) non modélisé.
