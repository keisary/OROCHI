# OROCHI — A8 « L'Œil » (microstructure order-flow 5 m)

## Verdict : NO-GO

| métrique (OOS, 724 j) | valeur | seuil |
|---|---|---|
| Sharpe net OOS (primaire A8-E04) | **0.166** | >= 0.8 |
| t-stat | **0.23** | >= 2 |
| DSR (n_trials = 9) | **0.099** | >= 0.95 |
| maxDD | 0.183 | < 0.25 |
| Sharpe a couts x2 | **-0.108** | >= 0.8 |
| turnover quotidien | 0.234 | — |
| rendement total OOS | +2.7 % | — |

**n_trials = 9** (tous pre-enregistres dans `trials.jsonl` avant le run OOS ; chaine de hash
verifiee par `run.py`). Un seul seuil passe (maxDD). Les 9 essais sont negatifs ou nuls
(meilleur Sharpe OOS : 0.166). **Aucun GO.**

## Hypothèse

Les features d'order-flow calculees sur klines 5 m (taker buy ratio, CVD cumule, imbalance
multi-fenetres, volume/trades z, range, position vs VWAP, momentum 1-4 h) refletent un flux
informe persistant et predisent le rendement cross-sectionnel des perps au-dela des couts.
Activation : long top 20 % / short bottom 20 % par date, |w|=1 dollar-neutre, rebalancement
quotidien ; le lissage des poids cibles (moyenne glissante) doit ramener le turnover sous le
seuil ou les 6 bps/cote restent soutenables.

## Donnees et protocole

- **Intraday** : 30 perps USDT-M (top 30 quote_volume median 2023-06-01 -> 2024-05-31, annee
  d'entrainement du 1er fold), klines 5 m Binance `data.binance.vision` du 2023-06-01 au
  2026-05-31, 9 454 032 barres, 288 barres/jour, grille complete (WLD depuis 2023-07-24).
  Script reprenable `scripts/fetch_intraday.py` -> `D:/OROCHI/data/intraday_a8/` (hors git).
- **Quotidien** : `PanelStore('D:/OROCHI/data').read_panel('crypto_1d')` + `funding_1d`,
  tronques a `ts <= 2026-05-31`. **Hold-out 2026-06-01 -> 2026-12-21 jamais lu** (ni features,
  ni labels, ni splits) ; `load_daily` et `truncate_cutoff` appliquent la coupure, testee.
- **Univers** : regle S0 reproduite (`eligibility` : top 50 par quote_volume median 30 j,
  historique >= 30 j), intersectee avec les 30 symboles intraday ; poids renormalises |w|=1.
- **Walk-forward purge** : train 365 / test 90 / embargo 7 sur 2023-06-01 -> 2026-05-31
  (1096 j) -> OOS = union des fenetres test = **724 j du 2024-06-07 au 2026-05-31** (9 folds).
- **Couts** : taker 5 bps + slippage 1 bp sur le turnover, funding 1d facture aux poids,
  stress x1.5 / x2 (`CostModel`, `run_panel_backtest`, `summarize_metrics` du socle).

## Features (21, causales, par symbole-jour UTC)

`tbr_1d` (taker_buy_base/volume, borne [0,1]) ; `imb_1b/4b/12b/4h/1d/3d` = (2*achats-ventes)
/volume sur 5 m / 20 m / 1 h / 4 h / 1 j / 3 j ; `cvd_z`, `cvd3_z` = CVD journalier (et 3 j)
normalise par l'ecart-type des 30 jours anterieurs ; `qvol_z`, `trades_z`, `avg_trade_z`,
`rv_z` = z temporels (fenetre 30 j decalee d'un jour, donc strictement passe) ; `range_1d`,
`range_4h` ; `close_vwap_1d`, `close_vwap_4h` (VWAP = somme quote_volume / somme volume) ;
`mom_1h`, `mom_4h`, `mom_1d`, `ret_1d`. Signal a la cloture de j -> poids appliques au
rendement j -> j+1 (convention du moteur). Tests : bornes, agregation, CVD, **no-lookahead**
(perturbation du futur sans effet ; decalage d'un jour = decalage des poids).

## Essais pre-enregistres et resultats OOS (724 j, couts 5+1 bps, funding, n_trials=9)

| id | signal (composite z, signe) | lissage | Sharpe | t | DSR | maxDD | turnover | Sharpe x2 |
|---|---|---|---|---|---|---|---|---|
| A8-E01 | flow rapide : imb_4h+imb_1d+cvd_z+close_vwap_4h | 1 | -0.906 | -1.28 | 0.003 | 0.487 | 1.553 | -2.256 |
| A8-E02 | reversal de E01 | 1 | -1.797 | -2.53 | 0.000 | 0.646 | 1.553 | -3.148 |
| A8-E03 | flow lent : cvd3_z+imb_3d+close_vwap_1d | 1 | -0.885 | -1.25 | 0.003 | 0.546 | 1.079 | -1.768 |
| **A8-E04 (primaire)** | **flow lent : cvd3_z+imb_3d+mom_4h** | **10** | **0.166** | **0.23** | **0.099** | **0.183** | **0.234** | **-0.108** |
| A8-E05 | flow lent+VWAP : cvd3_z+imb_3d+close_vwap_1d | 10 | -0.056 | -0.08 | 0.055 | 0.210 | 0.227 | -0.330 |
| A8-E06 | contrarien : -imb_3d-imb_1d-imb_4h | 10 | -1.240 | -1.75 | 0.001 | 0.412 | 0.251 | -1.547 |
| A8-E07 | reversal activite : -qvol_z-trades_z-rv_z | 1 | -0.441 | -0.62 | 0.016 | 0.401 | 1.012 | -1.255 |
| A8-E08 | reversal range : -range_4h-range_1d-imb_12b | 1 | -1.386 | -1.95 | 0.000 | 0.606 | 1.197 | -2.330 |
| A8-E09 | LightGBM 21 features, par fold | 5 | -0.331 | -0.47 | 0.023 | 0.470 | 0.428 | -0.526 |

References meme periode / meme univers : `tsmom_30` Sharpe 0.039 (t 0.06, turnover 0.200,
total -24.3 %) ; `random_5_5` Sharpe -0.058. Le primaire bat ces references mais echoue a tous
les seuils de performance.

## Pourquoi le train ne s'est pas reproduit (diagnostic)

- **Annee d'entrainement 2023-06-01 -> 2024-05-31** (365 j, strictement avant l'OOS) : E04
  Sharpe **3.09**, turnover 0.21, total +86.7 % -> selectionnee comme primaire sur ce seul an.
- **Decoupage OOS d'E04** : 2023-06/2024-06 SR 3.13 (+86.7 %, +17.7 bps/j) ; 2024-06/2025-06
  SR -0.18 (-5.7 %, -1.0 bps/j) ; 2025-06/2026-06 SR 0.63 (+9.5 %, +2.9 bps/j). L'effet est
  concentre sur l'annee qui a servi a choisir features/poids : aucune persistance OOS.
- **Decomposition OOS d'E04** (moyennes/jour) : brut +2.46 bps, couts -1.40 bps, funding
  -0.21 bps -> net +0.85 bps/j pour un ecart-type de ~100 bps/j (Sharpe 0.17).
- **ICs train (annee 1, Spearman cross-section vs rendement j->j+1)** : range_4h -0.069
  (t -4.8), trades_z -0.062 (t -5.3), qvol_z -0.059, rv_z -0.056, ret_1d -0.042 ; cvd3_z
  +0.022 (t 1.8) ; imb_1d -0.006 (t -0.6). Les effets "reversal d'activite/range" etaient
  deja les plus forts sur le train et sont aussi negatifs OOS (E07, E08).
- **Puissance statistique** : avec T = 724 j et n_trials = 9, atteindre DSR >= 0.95 exige un
  Sharpe annualise ~2.25 (et t >= 2 exige ~1.42). Les bps disponibles apres couts sont trop
  maigres pour ce barème, meme si le signe etait bon.

## 3 raisons de ne pas croire

1. **Surapprentissage du train** : le primaire E04 a ete choisi parmi ~30 configurations
   explorees sur la seule annee 2023-24 (Sharpe 3.09 in-sample) ; OOS 0.17. Les 9 essais
   pre-enregistres echouent, et le DSR = 0.099 avec n_trials = 9 le confirme.
2. **Effet micro-structurel non durable** : le signal order-flow (imbalance/CVD) est quasi
   nul en IC cross-sectionnel des le depart (|IC| <= 0.02, t < 2 sur le train) ; les seuls
   effets visibles (range/activite, reversal) ne survivent ni au changement de regime ni aux
   couts (turnover 1.0-1.5/j -> -1.4 a -2.3 Sharpe a couts x2).
3. **Donnees et protocole** : univers fixe de 30 perps choisi a posteriori sur une annee
   (biais de selection/survie limite mais reel), OOS de 724 j seulement (DSR tres exigeant),
   couts modelises a 6 bps/cote sans impact de marche ni funding intraday, et 5 m Binance
   unique source (pas de verification croisee).

## Fichiers

`approaches/a8_oeil/{README.md,REPORT.md,trials.jsonl,run.py,src/*.py,tests/*.py,scripts/fetch_intraday.py}` ;
`reports/A8.json` ; donnees dans `D:/OROCHI/data/intraday_a8/` (hors worktree, hors git).
Repro : `"$PY" approaches/a8_oeil/run.py --out reports/A8.json` (18 s, chaine `trials.jsonl`
verifiee) ; tests : `"$PY" -m pytest approaches/a8_oeil/tests -q` -> 17 passed.
