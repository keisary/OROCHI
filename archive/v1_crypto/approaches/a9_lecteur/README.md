# A9 — Le Lecteur
Sentiment/événement **point-in-time** sans clé API, score lissé → poids cross-section.
- **Idée** : un score de sentiment horodaté (news/indice) lissé puis normalisé en
  z-score prédit le régime de marché ; on l'applique au panier top-50 éligible
  (long-only ou long/short selon l'essai), poids renormalisés `|w|=1`.
- **Sources (sans clé)** : Fear & Greed alternative.me 2018→ (seul historique long,
  utilisé en dev) ; GDELT DOC (~3 mois), RSS Cointelegraph/CoinDesk, CoinGecko
  trending (récents, recouvrent le hold-out → pipeline testé sur fixtures seulement).
- **Features** : FNG centré `(v-50)/50`, moyenne 7 j, z-score glissant 365 j
  (min 180), delta 7 j ; **décalage strict 1 jour** (horodatage < date de barre) ;
  news bucketed par jour UTC J → utilisable à partir de la barre J+1.
- **Modèles / essais** (`n_trials = 4`, pré-enregistrés dans `trials.jsonl`) :
  E01 régime long-only z>0 (primaire) ; E02 long/short z signé ; E03 contrarien
  FNG<25/>75 ; E04 logistique walk-forward purgé sur features FNG.
- **Protocole** : panel tronqué `ts <= 2026-05-31` (hold-out jamais lu) ; top 50
  volume quote médian 30 j, hist ≥ 30 j ; coûts taker 5 + slippage 1 bp + funding ;
  walk-forward 365/90/7 ; OOS dev 2 086 j (2020-09-14 → 2026-05-31).
- **Résultat** : **NO-GO** — E01 Sharpe OOS 0.443, t 1.06, DSR 0.50, maxDD 0.83 ;
  détail et limites dans `REPORT.md` / `reports/A9.json`.
- **Code** : `src/sentiment.py` (FNG + lexique), `src/news.py` (GDELT/RSS,
  mapping ticker→symbole, agrégation), `src/strategy.py` (univers, poids, backtest),
  `run.py` (reproductible), `tests/` (18 tests dont no-lookahead).
- **Lancer** : `"$PY" approaches/a9_lecteur/run.py --out reports/A9.json`
  et `"$PY" -m pytest approaches/a9_lecteur/tests -q`.
