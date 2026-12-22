# A7 — Le Réseau (GNN cross-asset, graphe de corrélations dynamique)

**Hypothèse (H1)** : un GCN sur graphe dynamique de corrélations (top-k par nœud) extrait des spillovers cross-asset et prédit mieux la cross-section qu'un MLP apparié sans graphe, lui-même > `tsmom_30`.

## Protocole
- Panel `crypto_1d` + `funding_1d`, dernière barre en cours exclue ; **hold-out ≥ 2026-06-01 jamais lu** : panel tronqué à `ts <= 2026-05-31` UTC avant features/labels/splits.
- Univers : top-50 par volume quote médian 30 j, historique ≥ 30 j (règle `tools/run_baselines.py`), poids renormalisés `|w|=1` chaque jour, dollar-neutres.
- Walk-forward purgé : train 365 / test 90 / embargo 7 ; les 7 derniers jours du train sont purgés (horizon de la cible).
- OOS (union des fenêtres test) : 2020-09-14 → 2026-05-31, 2086 jours. Coûts : taker 5 bps + slippage 1 bp sur turnover + funding journalier ; stress ×1.5, ×2.

## Features, graphe, modèle
- Nœuds = top-50 du jour ; 6 features z-scorées cross-sectionnellement : `ret_1`, `ret_5`, `ret_30`, `vol_30`, `funding_7`, `log quote_volume`.
- Arêtes = top-k corrélations positives roulantes 30 j (symétrisées, sans diagonale), `Â = D^{-1/2}(A+I)D^{-1/2}`.
- GCN torch maison : `H1 = relu(Â X W1)`, `H2 = Â H1 W2` (2×32), tête linéaire → score par nœud. Cible : `fwd_ret_7` z-scorée par date (clip ±3). AdamW, 30 epochs, lr 1e-3, wd 1e-3, batch 64 graphes, seed 42.
- Contrôle MLP : mêmes features, profondeur, largeur, seed, epochs ; aucune propagation de graphe.
- Portefeuille primaire : poids continus = score démeané / Σ|score démeané| (`|w|=1`).

## Slate pré-enregistré (`trials.jsonl`, n_trials = 4)
E01 GCN k=5 continu (primaire) · E02 MLP contrôle · E03 GCN k=10 · E04 GCN k=5 top-10/bottom-10.

## Lancer
`PY313 approaches/a7_reseau/preregister.py` (déjà exécuté) puis `PY313 approaches/a7_reseau/run.py --out reports/A7.json` ;
tests : `PY313 -m pytest approaches/a7_reseau/tests -q` (21 tests). **NO-GO** — E01 : Sharpe net OOS −0.600 (t −1.43,
DSR 0.002, maxDD 0.924, ×2 −0.852) ; MLP contrôle −0.551 ; GCN ≤ MLP. Détail dans `REPORT.md`.
