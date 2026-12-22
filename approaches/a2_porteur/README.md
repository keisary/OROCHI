# A2 — Le Porteur (carry de funding cross-sectionnel)

**Idée** : sur les perps USDT-M, le funding est payé par les longs aux shorts. Un funding très
positif signale un positionnement long surchauffé → on vend ; un funding négatif → on achète.
Book dollar-neutre (Σw = 0), gross Σ|w| = 1, sur l'univers liquide.

**Protocole** (juge OROCHI, `docs/briefs/COMMON.md`, identique à S0) : univers top 50 par volume quote médian 30 j (historique ≥ 30 j) ; `crypto_1d` + `funding_1d` via `PanelStore("D:/OROCHI/data")`,
tronqués à `ts <= 2026-05-31` (hold-out 2026-06-01 → 2026-12-21 jamais lu) ; coûts taker 5 bps + slippage 1 bp sur le turnover, funding journalier facturé aux poids, stress ×1.5 et ×2 ;
walk-forward purgé train 365 / test 90 / embargo 7, OOS = union des fenêtres test (2086 jours) ; DSR avec n_trials = 14. Seuils : Sharpe net OOS ≥ 0.8, t ≥ 2, DSR ≥ 0.95, maxDD < 0.25,
Sharpe ×2 ≥ 0.8, bat `tsmom_30` (0.741 / 1.77) et `random_5_5` (−0.239) — S0 dev-only 2086 j.

**Features** : funding quotidien lissé (3 / 7 / 14 / 30 j) et décalé de 1 jour — le signal de t
n'utilise que le funding ≤ t−1 ; z-score cross-sectionnel dans l'univers éligible. Options :
exclusion du funding extrême |f| > 0.3 %/j (winsorisé, squeeze) ; résidualisation du funding sur
le momentum 30 j (régression cross-sectionnelle par date) ; volatilité 30 j pour `−z/vol`.

**Modèle** : aucune régression temporelle, aucun paramètre ajusté — que des règles
cross-sectionnelles. 14 variantes pré-enregistrées dans `trials.jsonl` (A2-E01..E14) : lissage,
seuil |z| > 1, résidualisation momentum, pondération −z/vol ou quintiles top/bottom 20 %,
rebalance 1 / 2 / 5 j, exclusion du funding extrême, et 3 combinaisons dont la primaire A2-E12.

**Rejouer** : `PY=C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe` ; `"$PY" approaches/a2_porteur/preregister.py`
(déjà fait) puis `"$PY" -m approaches.a2_porteur.run --out reports/A2.json` ; tests : `"$PY" -m pytest approaches/a2_porteur/tests -q` (20 tests, dont no-lookahead).
