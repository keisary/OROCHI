# A8 — L'Œil (microstructure order-flow, klines 5m)

**Idée** : sur les perps USDT-M liquides, les features d'order-flow intraday (taker buy ratio,
imbalance multi-fenêtres, CVD cumulé, volume/trades z, range, close vs VWAP, momentum 1-4 h)
calculées sur klines 5 m prédisent le rendement cross-sectionnel du lendemain.
Signal par activation : long top quintile / short bottom quintile (6/6 noms), |w|=1, net 0,
rebalancement quotidien ; lissage optionnel des poids cibles pour réduire le turnover.

**Données** (`scripts/fetch_intraday.py`, reprenable, archives `data.binance.vision`) :
30 perps top-30 quote_volume médian 2023-06-01 -> 2024-05-31, klines 5 m du 2023-06-01 au
2026-05-31 (9,45 M barres) dans `D:/OROCHI/data/intraday_a8/` (hors git) ; panneau quotidien
`crypto_1d` + `funding_1d` pour rendements/coûts/funding et univers éligible top 50 (règle S0).
**Tout est tronqué à ts <= 2026-05-31 : le hold-out 2026-06-01 -> 2026-12-21 n'est jamais lu.**

**Protocole** : walk-forward purgé train 365 / test 90 / embargo 7 sur 2023-06-01 -> 2026-05-31
(1096 j) ; OOS = union des fenêtres test (724 j, 2024-06-07 -> 2026-05-31) ; coûts taker 5 bps
+ slippage 1 bp sur le turnover ; funding 1d facturé aux poids ; stress coûts x1.5 / x2 ;
métriques `socle.backtest.metrics.summarize_metrics` (n_trials = essais pré-enregistrés).

**Features** (21, causales, par symbole-jour UTC) : `tbr_1d`, `imb_1b/4b/12b/4h/1d/3d`,
`cvd_z`, `cvd3_z`, `qvol_z`, `trades_z`, `avg_trade_z`, `range_1d`, `range_4h`,
`close_vwap_1d`, `close_vwap_4h`, `mom_1h`, `mom_4h`, `mom_1d`, `rv_z`, `ret_1d`.

**Modèle** : 9 essais pré-enregistrés (`trials.jsonl`) — composites z cross-sectionnels
winsorisés + top/bottom 20 %, plus un LightGBM par fold ; primaire **A8-E04**
(`cvd3_z + imb_3d + mom_4h`, poids lissés 10 j).
**Verdict : NO-GO** (détails `REPORT.md`, `reports/A8.json`) — Sharpe OOS 0.166, t 0.23,
DSR 0.099, maxDD 0.183, Sharpe x2 -0.108, turnover 0.234, n_trials 9.

**Repro** : `"$PY" approaches/a8_oeil/scripts/fetch_intraday.py` ;
`"$PY" -m pytest approaches/a8_oeil/tests -q` (17 tests) ;
`"$PY" approaches/a8_oeil/run.py --out reports/A8.json` (ou `-m approaches.a8_oeil.run`).

**Code** : `src/features.py` (features pures), `src/signal.py` (z, quantiles, lissage,
éligibilité), `src/ml.py` (LightGBM walk-forward), `src/evaluate.py` (univers, splits, coûts,
verdict), `run.py`, `scripts/fetch_intraday.py`, `tests/`.
