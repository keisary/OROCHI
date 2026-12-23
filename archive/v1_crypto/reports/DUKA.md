# DUKA — Trend multi-actifs (Dukascopy 1d) — NO-GO

DEV **2003-05-04 → 2018-12-31** seulement (hold-out 2019-01-01 → 2026-12-19 jamais lu).
**n_trials = 138** (115 cumul projet + 23 DUKA pré-enregistrés, chaîne SHA-256 valide).
Candidat principal a priori DUKA-E03 (V1 multi-horizons signe, vol cible 10 %, cap 8 %,
bande 0,5/50, coûts 0,5×spread + 0,5 bp) : **Sharpe net −0,482, t −2,23, DSR 0,000,
maxDD 0,557, ×2 −0,852, turnover 0,404** → échoue 5 seuils sur 6.

| id | config | Sharpe | t | DSR | maxDD | ×2 | turn | brut |
|---|---|---|---|---|---|---|---|---|
| E01 | baseline TSMOM 12 m | −0,115 | −0,53 | 0,001 | 0,268 | −0,225 | 0,114 | −0,005 |
| E02 | equal-weight long-only | 0,132 | 0,61 | 0,022 | 0,131 | −0,072 | 0,096 | 0,337 |
| **E03** | **V1 candidat** | **−0,482** | **−2,23** | **0,000** | **0,557** | **−0,852** | 0,404 | −0,112 |
| E07 | V5 hebdo | −0,333 | −1,54 | 0,000 | 0,441 | −0,500 | 0,181 | −0,165 |
| E18 | V7 nested WF | −0,254 | −1,09 | 0,000 | 0,435 | −0,455 | 0,236 | — |
| E21 | V10 XSMOM mensuel | 0,088 | 0,41 | 0,013 | 0,248 | 0,054 | 0,032 | 0,121 |
| E22 | V11 lents mensuel | 0,085 | 0,39 | 0,012 | 0,248 | 0,046 | 0,039 | 0,124 |
| E23 | V12 non-FX lents mensuel | 0,338 | 1,56 | 0,142 | 0,068 | 0,327 | 0,004 | 0,348 |

Univers 48 instruments (36 FX, 9 indices, XAU, 2 énergies, 0 obligation) après filtre de
coût (spread médian ≤ 10 bps, vol 4-40 %, ≥ 500 barres valides). Le trend 2003-2018 est
~0 brut sur ce sous-univers dominé par le FX ; les horizons 5/21 j sont un reversal négatif
(E16 brut −0,244) ; le turnover du multi-horizons coûte 2,6 %/an (V1). Le meilleur cas E23
(0,338) reste loin du DSR (~0,95 requis) et repose sur 12 instruments 2012-2018 à vol
réalisée 2,4 %. Détails : `approaches/duka/REPORT.md` ; JSON : `reports/DUKA.json`.
