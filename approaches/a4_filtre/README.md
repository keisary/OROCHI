# A4 — Le Filtre (méta-labeling / triple-barrière)

**Idée.** Un classifieur méta (LightGBM) apprend à prédire la réussite des signaux primaires `tsmom_30`
(signe du retour 30 j) sur l'univers top-50 volume. On ne garde que p(win) > seuil, taille ∝ (p − seuil).

**Label triple-barrière.** Entrée = `close[t]` ; σ = vol réalisée 20 j × √14 ; barrières ±1.5·σ sur
H = 14 j ; parcours des barres t+1…t+14 par `high`/`low` ; 1 si la barrière favorable est touchée d'abord,
0 sinon (échec, temps, ou deux barrières dans la même barre → 0 conservateur). Positifs : 18.9 %.

**Features (au temps t, causales).** side, vol_20, ret_5, ret_30, funding_z (funding 7 j z cross-sectionnel),
taker_ratio, dist_sma20, age, z_qvol30, dispersion (std des retours du jour), beta_btc (60 j).

**Protocole.** Walk-forward purgé train 365 / test 90 / embargo 7 ; LGBM (200 arbres, lr 0.05, 15 feuilles,
min_child 100, subsample/colsample 0.8, λ=5, seed 42) ré-entraîné par fold sur les signaux train dont le
label se termine avant `test_start` (purge t+14 < test_start). Poids renormalisés |w|=1 par jour ; coûts
taker 5 bps + slippage 1 bp (×1 et ×2), funding journalier ; DSR avec n_trials = 2.
**Dev uniquement** : panel tronqué à 2026-05-31 ; hold-out 2026-06-01 → 2026-12-21 non touché.

**Essais pré-enregistrés** (`trials.jsonl`) : A4-E01 seuil 0.55 ; A4-E02 seuil 0.60.
**Run.** `"$PY" -m approaches.a4_filtre.run --out reports/A4.json` → `reports/A4.json`.
**Tests.** `"$PY" -m pytest approaches/a4_filtre/tests -q` → 15 tests (triple-barrière, causalité features,
no-lookahead shift 1 bar, purge, seuil/sizing, univers, gates). Verdict : NO-GO (voir `REPORT.md`).
