# DUKA — Trend multi-actifs (Dukascopy 1d)
**Idée.** Le time-series momentum (Moskowitz-Ooi-Pedersen 2012 ; Hurst-Ooi-Pedersen 2017)
est une prime lente, diversifiée et à faible turnover. Test hors crypto sur le panel
Dukascopy `duka_1d` (93 instruments CFD : FX, indices, métaux, énergies, obligations ;
2003-05-04 → 2026-12-19), avec un split pré-enregistré **DEV ≤ 2018-12-31** et hold-out
2019+ jamais lu.
**Données / univers.** Nettoyage causal par barre (OHLC cohérent, range ≤ 50 %, spread
0-200 bps, |ask/close−1| ≤ 2 %, |saut| ≤ 20 %). Écran DEV : ≥ 500 barres valides, ≤ 1 %
invalides, spread médian ≤ 10 bps, vol 4-40 % → **48 instruments** (36 FX, 9 indices, XAU,
LIGHT, BRENT ; 0 obligation) ; filtre causal quotidien (barre valide, ≥ 253 barres,
spread médian glissant 252 j ≤ 10 bps). Moyenne 29,8 actifs/jour (13 en 2005 → 43 en 2018).
**Coûts.** Σ|Δw|·(0,5·spread_bps_t + 0,5 bp)/10⁴, spread du jour t ; stress ×2 ; pas de funding.
**Système.** Signaux moyenne des signes de r_5/21/63/126/252 ; vol EWMA 63 j (plancher 4 %) ;
poids ∝ score/σ, vol cible 10 % via covariance 63 j, cap 8 %, brut ≤ 3×, bande 0,5/50.
**Essais.** 23 essais pré-enregistrés (chaîne SHA-256) : 2 baselines, 6 variantes V1-V6,
9 ablations, 1 nested walk-forward (train 756 / test 252 / embargo 5), 5 diagnostics
batch 2-3 (non-FX, weekday, XSMOM, mensuel) ; n_trials total = 115 + 23 = **138**.
**Résultat.** **NO-GO**. Candidat principal DUKA-E03 : Sharpe net −0,482, t −2,23, DSR 0,000,
maxDD 0,557, ×2 −0,852, turnover 0,404. Baseline 12 m −0,115 ; equal-weight +0,132 ; meilleur
cas E23 (non-FX, lents, mensuel) 0,338 brut 0,348, DSR 0,142, vol réalisée 2,4 %. Le trend n'a
pas d'edge exploitable sur l'univers low-cost Dukascopy 2003-2018 (75 % FX, pas de taux/commodités),
et les coûts tuent le turnover du multi-horizons.
**Reproduire.** `"$PY" -m approaches.duka.run --out reports/DUKA.json` (~23 s) ;
tests : `"$PY" -m pytest approaches/duka/tests -q` (16 verts) ; détails dans `REPORT.md`, `LIT.md`, `PREREGISTRATION.md`, `CHECKPOINT.md`.
