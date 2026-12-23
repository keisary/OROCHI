# DUKA1H — Dukascopy intraday 1h : overnight drift, sessions, momentum intraday

**Idée.** Sur barres 1h (93 instruments Dukascopy, DEV 2015-2020), tester les phénomènes invisibles en
daily : prime overnight des indices (close 16:00 ET → open 09:00 ET), momentum intraday (Gao et al.
2018), effets de session FX (Londres/NY), TSMOM 1-120 h, cross-section, gap de week-end, overnight XAUUSD.

**Protocole.** DEV seule (2015-01-01 → 2020-12-31), hold-out 2021-2026 jamais lu. 79 instruments (78
tradables). Nettoyage OHLC/range/saut. Moteur deux couches gap + corps de barre : l'overnight long entre
à la clôture et sort à l'open (rendement exact `open(t+1)/close(t)−1`). Coûts : spread proxy = médiane DEV
de `spread/close` (`duka_1d`) ; coût/jambe = 0,5·spread + 0,5 bp ; stress ×2. Juge : rendements agrégés
par jour UTC (2 192 jours), Sharpe ×√252, t, DSR(162), maxDD, turnover/jour, sous-périodes 2015-16 /
2017-18 / 2019-20.

**Features / signaux.** Fenêtres de séance locales (US 09:00-16:00 ET, Berlin 09:00-18:00, Londres
08:00-17:00, Tokyo, HK, Sydney) ; clôture d'ancre 22:00 UTC (TSMOM/XSMOM) ; 1er retour de séance (Gao) ;
rendements 06-08 / 12-14 UTC (sessions FX) ; 1re barre du dimanche (gap week-end) ; SMA200 des clôtures
de séance ; EWMA vol (vol targeting).

**Modèle.** 23 essais pré-enregistrés (`trials.jsonl`, chaîne SHA-256) : 3 baselines, 8 overnight, 4
intraday/session, 4 TSMOM/reversal, 2 cross-section, 2 autres ; 1 nested walk-forward (train 252 / test
63) et 1 vol targeting. Règles déterministes, aucun seed.

**Résultat.** NO-GO : candidat E05 Sharpe net −0,037 (brut 0,455), meilleur essai non-baseline E09 0,176,
baseline E01 0,536. La prime overnight est réelle (6-19 %/an bruts, Sharpe 0,43-0,92) mais absorbée par
les coûts (2 jambes/jour = 6-22 %/an). n_trials total = 162.

**Repro.** `"$PY" -m approaches.duka1h.run --out reports/DUKA1H.json` ;
`"$PY" -m pytest approaches/duka1h/tests -q` (18 verts, dont no-lookahead).
Détails : `LIT.md`, `PREREGISTRATION.md`, `REPORT.md`, `reports/DUKA1H.md`.
