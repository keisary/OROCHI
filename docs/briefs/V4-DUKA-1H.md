# OROCHI v4 — chantier Dukascopy intraday (barres 1h, 93 instruments)

Lis `docs/OBJECTIVE.md` (objectif + critères), `docs/briefs/COMMON.md`, `docs/briefs/V2-DEEP.md`.
Le chantier Dukascopy **quotidien** (v3) a conclu NO-GO : le TSMOM 2003-2018 sur 48 instruments
low-cost est ~0 brut, coûts = tout le reste. Ce chantier-ci teste une classe d'hypothèses
**différentes** : les phénomènes **intraday / overnight** (documentés dans la littérature,
invisibles en daily), sur un jeu de données jamais utilisé.

## Données (prêtes, lecture seule)
- `D:/OROCHI/data/panels/duka_1h.parquet` : 93 instruments, **2015-01-01 → 2026-12-18**,
  5 413 405 barres 1h. Colonnes : `ts, symbol, open, high, low, close, volume, ask_close (NaN), spread (NaN)`.
  ⚠ Pas de ask dans la source 1h (bid seul).
- **Coût** : spread proxy = médiane par instrument du spread relatif (`spread/close` de
  `duka_1d`, par ex. médiane 2019-2021) × 0,5 (demi-spread) + slippage 0.5 bp ; stress ×2.
  À documenter dans `PREREGISTRATION.md` avant tout run.
- Lire : `PanelStore("D:/OROCHI/data").read_panel("duka_1h")` (attention : 180 Mo, charger par
  instrument ou filtrer par ts).

## Split pré-enregistré (à figer AVANT toute évaluation)
- **DEV** : 2015-01-01 → **2020-12-31**.
- **HOLDOUT** : **2021-01-01 → 2026-12-18** — INTERDIT jusqu'à l'ouverture unique par
  l'orchestrateur (différent du holdout daily 2019-2026, qui reste intact aussi).

## Hypothèses à explorer (LIT.md d'abord : 4-8 références)
1. **Overnight drift** des indices actions : le rendement overnight (close → open) concentre
   la prime, l'intraday (open → close) est plat/négatif (Cliff-Cooper-Gulen 2008 ;
   Lou-Polk-Skouras 2019 « A Tug of War: Overnight versus Intraday Expected Returns »).
   → achat au close US, vente à l'open suivant (attention fuseaux UTC, coûts, week-ends).
2. **Intraday momentum / session effects** (Gao, Han, Li, Zhou 2018 « Market intraday momentum ») :
   le rendement de la première demi-heure prédit la dernière ; effets d'ouverture London/NY.
3. **Time-series momentum intraday** (lookbacks 1-24 h) et **reversal** court terme sur FX/indices.
4. **Cross-section intraday** (force relative entre instruments d'une même classe).
5. Autres si la littérature le suggère.

## Juge
- Rendements agrégés **au jour** (sum des rendements horaires nets) → Sharpe annualisé ×√252,
  t, DSR (n_trials = **cumul projet 139 + essais de ce chantier**), maxDD, turnover, ×2 coûts.
- Seuils OBJECTIVE : Sharpe ≥ 0.8 ; t ≥ 2 ; DSR ≥ 0.95 ; maxDD < 0.25 ; ×2 ≥ 0.8 ; ≥ 3 variantes ;
  ≥ 2/3 sous-périodes positives (2015-2016, 2017-2018, 2019-2020) ; turnover ≤ 1.0/j ; repro + review.
- **Baselines** à pré-enregistrer : buy&hold US500 (ou equal-weight indices) ; TSMOM 12 m daily.

## Livrables / règles
- `approaches/duka1h/{LIT.md, PREREGISTRATION.md, README.md, REPORT.md, CHECKPOINT.md, trials.jsonl,
  run.py, src/, tests/ (≥ 8, dont no-lookahead)}`, `reports/DUKA1H.json`, `reports/DUKA1H.md`.
- Worktree `D:/OROCHI/.worktrees/duka1h_deep`, branche `deep/duka1h` ; commits `DUKA1H: ...`.
- CHECKPOINT après chaque étape ; budget ≤ 40 essais pré-enregistrés ou 2 jours ; 429 → 5 min → relancer.
- Ne pas toucher aux autres dossiers ; hold-out jamais lu (DEV seulement).
