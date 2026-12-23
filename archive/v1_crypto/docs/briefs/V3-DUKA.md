# OROCHI v3 — chantier Dukascopy (multi-actifs : FX, indices, métaux, commodités, obligations)

Lis `docs/OBJECTIVE.md` (objectif + critères), `docs/briefs/COMMON.md` (le juge) et
`docs/briefs/V2-DEEP.md` (règles deep). Ce chantier ouvre un **nouveau jeu de données
jamais utilisé** — c'est le seul moyen d'obtenir un hors-échantillon propre après le
hold-out crypto consommé (A2-E38 NON CONFIRMÉ le 2026-12-23).

## Données (déjà prêtes, en lecture seule)
- `D:/OROCHI/data/panels/duka_1d.parquet` : 93 instruments, 2003-05-04 → 2026-12-19,
  441 865 barres. Colonnes : `ts, symbol, open, high, low, close (bid), volume (proxy),
  ask_close, spread (= ask_close − close)`.
- Lire : `from socle.data.store import PanelStore; PanelStore("D:/OROCHI/data").read_panel("duka_1d")`.
- Instruments : FX (~40 paires), indices (USA500/USATECH/USA30/DEU/FRA/JPN/GBR/…),
  métaux (XAU/XAG/XPT/XPD), commodités (BRENT, LIGHT, GAS, COPPER, COCOA, COFFEE, SUGAR,
  SOYBEAN), obligations (BUND, UKGILT, USTBOND), volatilité (VOL.IDXUSD), crypto CFD
  (spreads énormes : 22–810 bps médians → à exclure par le filtre de coût).
- Spread relatif = `spread / close`. Médiane par instrument de ~0,01 bp (FX majeurs) à
  150+ bps (crypto CFD). Filtre d'univers à définir et pré-enregistrer.

## Split pré-enregistré (à figer AVANT toute évaluation)
- **DEV** : 2003-05-04 → **2018-12-31**.
- **HOLDOUT** : **2019-01-01 → 2026-12-19** — INTERDIT jusqu'à l'ouverture unique par
  l'orchestrateur (après review du candidat GO).

## Coûts (à pré-enregistrer précisément)
- Coût par jour = Σ_i |Δw_{t,i}| × (0.5 × spread_bps_{t,i} + slippage_bps), spread_bps =
  spread/close × 10 000 (du jour t, connu à la clôture) ; slippage à fixer (ex. 0.5 bp).
- Stress ×2 (les deux composantes doublées). Pas de funding (spot/CFD sans funding).

## Juge
- Walk-forward purgé : train 3 ans (756 j) / test 1 an (252 j) / embargo 5 j — ou
  justification dans LIT.md si le design sans apprentissage n'en a pas besoin.
- Métriques : `socle.backtest.metrics` (Sharpe annualisé ×√252, t, DSR, maxDD, turnover),
  DSR avec `n_trials` = **cumul projet (115) + nouveaux essais de ce chantier**.
- Seuils d'acceptation (OBJECTIVE.md) : Sharpe net ≥ 0.8 ; t ≥ 2 ; DSR ≥ 0.95 ; maxDD < 0.25 ;
  ×2 ≥ 0.8 ; ≥ 3 variantes/seeds ; positif sur ≥ 2/3 sous-périodes (ex. 2003-2008, 2009-2013,
  2014-2018) ; turnover ≤ 1.0/j ; reproductible + revu.
- **Baseline à battre** (à pré-enregistrer) : règle TSMOM simple 12 mois (signe du rendement
  250 j) dollar-neutre par instrument, vol-target, mêmes coûts — et l'equal-weight long-only.

## Littérature attendue (LIT.md)
Moskowitz, Ooi, Pedersen (2012) Time-Series Momentum ; Hurst, Ooi, Pedersen (2017) A Century
of Evidence on Trend-Following ; Baltas & Kosowski ; Fung & Hsieh ; Asness et al. (2013)
Value and Momentum Everywhere ; littérature carry FX (Lustig et al.) ; vol targeting (Moreira & Muir) ;
pièges : coûts, crowding, crise 2011-2013 du trend, corrélation FX/indices en stress.

## Mission du builder
1. `LIT.md` (littérature + diagnostic du pourquoi le trend multi-actifs est un candidat).
2. Construction des features causales (rendements 1/5/21/63/126/252 j, vol réalisée, MA,
   vol-target, corrélations, spreads) et de l'univers filtré (coût).
3. Système : signaux TSMOM multi-horizons + allocation (vol target, plafonds, corrélation),
   variantes (signe vs z-score, multi-horizon, stop-loss, risk parity), baseline TSMOM simple.
4. ≥ 3 variantes pré-enregistrées, ablations, nested tuning DANS le train si hyperparams.
5. `trials.jsonl` (chaîne), `run.py` (reproductible), `tests/` (≥ 8, dont no-lookahead),
   `REPORT.md`, `reports/DUKA.json`, `CHECKPOINT.md` après chaque étape + commit immédiat.
6. Budget : ≤ 40 essais pré-enregistrés ou 2 jours ; 429 → 5 min → relancer.
7. Fin : verdict contre OBJECTIVE (candidat GO → l'orchestrateur ouvrira le hold-out).
