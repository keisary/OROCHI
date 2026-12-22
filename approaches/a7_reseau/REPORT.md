# A7 — Le Réseau : rapport d'évaluation

## Verdict : **NO-GO**

| métrique | valeur |
|---|---|
| Sharpe net OOS (E01, primaire) | **−0.600** |
| t-stat | **−1.43** |
| DSR (n_trials = 4) | **0.002** |
| maxDD | **0.924** |
| Sharpe coûts ×1.5 / ×2 | −0.726 / **−0.852** |
| turnover moyen / jour | 0.517 |
| n_trials (pré-enregistrés) | **4** |
| OOS | 2020-09-14 → 2026-05-31 (2086 jours, hold-out ≥ 2026-06-01 exclu) |

Aucun seuil de survie n'est atteint et le GCN ne bat pas le MLP apparié : **NO-GO**.

## Hypothèse (H1)
Un GCN sur graphe dynamique d'actifs (nœuds = top-50, arêtes = corrélations roulantes 30 j top-k) extrait des spillovers et prédit mieux la cross-section que les features individuelles seules. Attendu : **GCN > MLP contrôle > tsmom_30**.

## Protocole
- Panel `crypto_1d` + `funding_1d` (`PanelStore('D:/OROCHI/data')`), dernière barre en cours exclue ; **panel tronqué à `ts <= 2026-05-31` UTC avant features / labels / splits / évaluation** (hold-out final non lu).
- Univers : top-50 par volume quote médian 30 j, historique ≥ 30 j, règle exacte de `tools/run_baselines.py` reproduite dans `src/panel.py` ; poids `|w|=1` chaque jour, dollar-neutres, funding journalier facturé.
- Walk-forward purgé : train 365 / test 90 / embargo 7 (`socle.backtest.walkforward.purged_splits`) ; en plus, les 7 derniers jours du train sont purgés car la cible `fwd_ret_7` déborde sur l'embargo. OOS = union des fenêtres test (2086 jours).
- Nœuds top-50 du jour, 6 features z-scorées par date (clip ±5) : `ret_1`, `ret_5`, `ret_30`, `vol_30`, `funding_7` (moyenne 7 j), `log quote_volume`.
- Graphe : corrélations de Pearson des rendements 1 j sur 30 j terminés à t (causales, diag 0) ; top-k corrélations positives par nœud, symétrisées ; `Â = D^{-1/2}(A+I)D^{-1/2}`.
- GCN torch maison (sans torch_geometric) : `H1 = relu(Â X W1)`, `H2 = Â H1 W2` (2×32), tête linéaire → score par nœud. Cible = `fwd_ret_7` z-scorée cross-sectionnellement par date (clip ±3). AdamW 30 epochs, lr 1e-3, wd 1e-3, batch 64 graphes, seed 42.
- Contrôle MLP : mêmes features, 2×32, même seed / epochs / cible / portefeuille, même nombre de paramètres, graphe ignoré.
- Portefeuille primaire : poids continus = score démeané normalisé (`Σ|w|=1`). Coûts : taker 5 bps + slippage 1 bp sur turnover + funding ; stress ×1.5 et ×2.

## Essais pré-enregistrés (trials.jsonl, chaîne SHA-256 valide, n_trials = 4)

| essai | rôle | modèle | k | portefeuille | Sharpe net | t | DSR | maxDD | Sharpe ×1.5 | Sharpe ×2 | turnover |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A7-E01 | primaire | GCN 2×32 | 5 | continu | **−0.600** | −1.43 | 0.002 | 0.924 | −0.726 | −0.852 | 0.517 |
| A7-E02 | contrôle MLP | MLP 2×32 | — | continu | **−0.551** | −1.32 | 0.005 | 0.916 | −0.684 | −0.818 | 0.538 |
| A7-E03 | variante | GCN 2×32 | 10 | continu | −0.652 | −1.56 | 0.001 | 0.940 | −0.756 | −0.860 | 0.440 |
| A7-E04 | variante | GCN 2×32 | 5 | top-10/bottom-10 | −0.438 | −1.05 | 0.016 | 0.773 | −0.627 | −0.816 | 0.596 |

Référence (non comptée dans n_trials) : `tsmom_30` re-évalué sur le **même** OOS tronqué = Sharpe 0.741, t 1.77, DSR 0.763, maxDD 0.491, turnover 0.182. Les seuils COMMON citent `tsmom_30` à Sharpe 0.80 / t 2.00 (S0, OOS complet).

## Seuils de survie (E01)

| critère | seuil | valeur | OK |
|---|---|---|---|
| Sharpe net OOS | ≥ 0.80 | −0.600 | non |
| t-stat | ≥ 2.00 | −1.43 | non |
| DSR (n=4) | ≥ 0.95 | 0.002 | non |
| maxDD | < 0.25 | 0.924 | non |
| Sharpe à coûts ×2 | ≥ 0.80 | −0.852 | non |
| bat `tsmom_30` (0.80 ; 2.00) | > | −0.600 ; −1.43 | non |
| bat `random_5_5` | > −0.88 | −0.600 | oui |
| GCN > MLP contrôle | > | −0.600 < −0.551 | non |

Verdict : **NO-GO** (7 critères sur 8 échouent, dont GCN > MLP).

## Diagnostic (analyse post-évaluation, aucun nouvel essai)
- **Il y a un peu de signal, mais trop faible** : IC cross-sectionnelle quotidienne score vs rendement 1 j suivant = 0.023 (t = 4.09) pour le GCN, 0.030 (t = 5.41) pour le MLP (2085 jours OOS ; scores nuls hors fenêtres test). IC moyenne par fold vs cible `fwd_ret_7` z : GCN 0.044 (16/24 folds positifs), MLP 0.047 (19/24). MSE test ≈ 0.72–0.94 pour une cible de variance 1 (IC faible).
- **Le graphe n'apporte rien** : corrélation des scores GCN/MLP = 0.576 ; à k=10 le GCN fait encore moins bien (−0.652). Après z-score cross-sectionnel (qui retire le facteur marché), la propagation `ÂX` réinjecte surtout de la variation commune et dilue le signal idiosyncratique ; le MLP fait mieux en IC comme en Sharpe.
- **Les coûts tuent le brut** : Sharpe brut 0.163 seulement, puis funding **6.31 bp/j** + frais **3.10 bp/j** (turnover 0.517) contre un rendement brut moyen de +2.02 bp/j → net −7.39 bp/j ; vol journalière 2.35 %. Net négatif chaque année sauf 2022 (+0.035) : 2020 −0.071, 2021 −0.413, 2023 −0.269, 2024 −0.318, 2025 −0.167, 2026 −0.337.
- **Ce que le réseau a appris** : surtout un tilt low-vol (corr(score, `vol_30`) = −0.43 GCN / −0.50 MLP), short momentum 30 j (−0.15/−0.11), et long funding (+0.08/+0.15). Or le funding cross-sectionnel est très dispersé (std 14 bp/j sur le top-50) : être long les noms à haut funding coûte ~6 bp/j, soit exactement le budget de rendement brut.
- **Régime** : la variante E04 (top-10/bottom-10) limite la casse (−0.438) mais ne passe aucun seuil ; l'univers n'atteint 50 nœuds que le 2020-11-17, donc 64 des 90 jours du fold 0 ont 34–49 nœuds (fold 0 = 4 % de l'OOS ; folds 1+ = 50 nœuds).

## 3 raisons de ne pas croire (au NO-GO comme au peu de signal)
1. **Un seul seed, zéro tuning, pas d'early stopping ni d'ensemble** : 30 epochs fixes et une seule architecture 2×32. La conclusion « GCN ≤ MLP » peut refléter l'optimisation (les IC quotidiennes positives montrent un signal résiduel) plutôt qu'une absence intrinsèque de valeur du graphe ; un GCN régularisé différemment ou entraîné sur un objectif de rang n'a pas été testé.
2. **Protocole OOS unique, non répliqué** : un seul panel (crypto perps USDT-M), OOS 2020–2026 incluant des régimes très différents ; le hold-out 2026-06+ n'a pas été lu. Rien ne garantit que le classement GCN/MLP tienne sur d'autres actifs, horizons ou en Phase 3.
3. **Le résultat négatif est dominé par le funding et le turnover, pas seulement par le signal** : brut +2.02 bp/j contre 9.41 bp/j de coûts ; le tilt low-vol/high-funding du modèle est structurellement coûteux. Un portefeuille contraint funding-neutre, un horizon de détention plus long ou une pénalité de turnover pourraient changer le verdict net — le NO-GO vaut pour cette implémentation et ce protocole de coûts.

## Reproductibilité
- `PY313 approaches/a7_reseau/preregister.py` (essais déjà enregistrés dans `trials.jsonl`, chaîne vérifiée) ;
- `PY313 approaches/a7_reseau/run.py --out reports/A7.json` (GPU CUDA, ~80 s) → `reports/A7.json` ;
- `PY313 -m pytest approaches/a7_reseau/tests -q` → 21 tests verts (dont `test_no_lookahead.py`, `test_dataset.py`, `test_graph.py`, `test_model.py`, `test_pipeline.py`).
- Code : `approaches/a7_reseau/src/{panel,graph,model,pipeline}.py` ; `run.py` ; `preregister.py`.
