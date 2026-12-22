# A2 — Le Porteur : carry de funding cross-sectionnel `NO-GO`

## Hypothèse
Le funding des perps rémunère les shorts quand il est positif et les longs quand il est négatif.
Un carry cross-sectionnel long low-funding / short high-funding, dollar-neutre, sur l'univers
liquide (top 50 volume), redevient rentable si l'on raffine le signal brut `carry_7` (S0 dev-only :
Sharpe 0.248, t 0.59, 2086 j). H1 : lissage, seuil, neutralisation momentum, pondération, rebalance plus lente
et exclusion des squeezes améliorent le carry.

## Protocole (juge OROCHI, identique à S0)
- Données : `PanelStore("D:/OROCHI/data")`, `crypto_1d` + `funding_1d` (somme des fixings du jour).
  **Panel tronqué à `ts <= 2026-05-31` UTC** ; hold-out 2026-06-01 → 2026-12-21 jamais lu
  (aucun chiffre postérieur au 2026-05-31 dans ce rapport). 2458 dates, 500 symboles.
- Univers : top 50 par volume quote médian 30 j, historique ≥ 30 j (moyenne 49.7 noms/jour OOS, min 34).
- Signal causal : funding lissé décalé de 1 jour (le poids de t n'utilise que funding ≤ t−1),
  z-score cross-sectionnel dans l'univers éligible ; poids dollar-neutres (Σw = 0), gross Σ|w| = 1.
- Coûts : taker 5 bps + slippage 1 bp sur le turnover, funding journalier facturé aux poids ;
  stress ×1.5 et ×2. Walk-forward purgé train 365 / test 90 / embargo 7 ; OOS = union des
  fenêtres test = 2086 jours (2020-09-14 → 2026-05-31). Aucun paramètre ajusté (règles pures).
- Métrique : Sharpe net OOS, t, DSR (`summarize_metrics`, n_trials = 14), maxDD, turnover.
- Pré-enregistrement : 14 essais A2-E01..E14 dans `approaches/a2_porteur/trials.jsonl` (chaîne
  de hash valide), écrits avant toute évaluation. Verdict GO ssi TOUS les seuils passent :
  Sharpe ≥ 0.8, t ≥ 2, DSR ≥ 0.95, maxDD < 0.25, Sharpe ×2 ≥ 0.8, bat `tsmom_30` (0.741 / 1.77)
  et `random_5_5` (−0.239) — valeurs S0 dev-only (2086 j).

## Résultats OOS (net de coûts, 2086 jours)

| id | variante (fenêtre, pondération, rebalance) | Sharpe | t | DSR | maxDD | Sh×2 | turnover | statut |
|---|---|---|---|---|---|---|---|---|
| A2-E01 | base 7 j, −z | 0.191 | 0.46 | 0.109 | 0.989 | 0.118 | 0.210 | échec |
| A2-E02 | lissage 3 j | 0.549 | 1.31 | 0.349 | 0.981 | 0.426 | 0.356 | échec |
| A2-E03 | lissage 14 j | 0.231 | 0.55 | 0.121 | 0.969 | 0.171 | 0.143 | échec |
| A2-E04 | lissage 30 j | 0.234 | 0.56 | 0.110 | 0.900 | 0.191 | 0.103 | échec |
| A2-E05 | seuil \|z\| > 1 | −0.064 | −0.15 | 0.027 | 1.032 | −0.155 | 0.483 | échec |
| A2-E06 | résidualisé sur momentum 30 j | −0.134 | −0.32 | 0.016 | 0.967 | −0.254 | 0.270 | échec |
| A2-E07 | −z / vol30 | 0.442 | 1.06 | 0.252 | 0.834 | 0.319 | 0.211 | échec |
| **A2-E08** | **quintiles top/bottom 20 %** | **1.068** | **2.55** | **0.788** | **0.520** | **0.860** | **0.272** | **échec** |
| A2-E09 | rebalance 2 j | 0.155 | 0.37 | 0.088 | 0.971 | 0.087 | 0.179 | échec |
| A2-E10 | rebalance 5 j | 0.757 | 1.81 | 0.529 | 0.872 | 0.701 | 0.135 | échec |
| A2-E11 | exclusion \|f\| > 0.3 %/j | −0.023 | −0.05 | 0.036 | 0.741 | −0.250 | 0.343 | échec |
| A2-E12 | primaire : 14 j + seuil + −z/vol + 2 j + excl. | −0.032 | −0.08 | 0.034 | 0.928 | −0.160 | 0.365 | échec |
| A2-E13 | 30 j résid. + −z/vol + 5 j + excl. | 0.072 | 0.17 | 0.056 | 0.464 | −0.017 | 0.098 | échec |
| A2-E14 | seuil + quintiles + 5 j + excl. | 0.165 | 0.40 | 0.084 | 0.973 | 0.101 | 0.258 | échec |

Meilleure variante : **A2-E08** (quintiles 20 %, quotidien, 7 j) — Sharpe 1.068, t 2.55, DSR 0.788,
maxDD 0.520, total +353 %, Sharpe ×1.5 = 0.964, ×2 = 0.860, PBO (14 configs) = 0.238.
Elle passe Sharpe ≥ 0.8, t ≥ 2, ×2 ≥ 0.8 et bat `tsmom_30`, mais **échoue sur DSR (0.788 < 0.95)
et maxDD (0.520 ≥ 0.25)**. Les 14 variantes échouent : le seuil DSR est le verrou principal.

Diagnostic A2-E08 (décomposition des sommes arithmétiques OOS) : prix brut +0.316, frais −0.340,
funding **+1.769** (le P&L vient quasi exclusivement du funding encaissé), net +1.745. Sharpe par
année : 2020 1.95 (109 j), 2021 3.09, 2022 −0.12, 2023 1.79, 2024 0.42, 2025 **−0.56**, 2026 2.34
(151 j, jusqu'au 2026-05-31). S0 dev `carry_7` = 0.248 (t 0.59, 2086 j) ; notre base A2-E01 (même signal décalé 1 j) = 0.191.

## Verdict : NO-GO
Aucune variante pré-enregistrée ne satisfait tous les seuils de COMMON. La meilleure (A2-E08)
échoue au DSR après 14 essais (0.788) et au drawdown (0.520). La variante primaire A2-E12 est
nulle (Sharpe −0.032).

## 3 raisons de ne pas croire
1. **Multiple testing et fragilité de la meilleure config.** 14 essais pré-enregistrés, DSR 0.788
   < 0.95, PBO 0.238 ; E08 est un pic isolé : les voisines dégringolent (quintiles + seuil +
   5 j + exclusion = 0.165 ; 7 j −z = 0.191 ; 14 j + seuil + −z/vol + 2 j + exclusion = −0.032).
   Un Sharpe 1.07 qui n'existe que dans une case d'une grille de 14, avec des voisins à 0.1-0.4,
   ressemble à de la chance sélectionnée, pas à un avantage robuste.
2. **Drawdown et dépendance de régime.** maxDD 52 % sur l'OOS (seuil 25 %), Sharpe 2025 = −0.56
   (total −24 %) et 2022 ≈ 0 ; l'essentiel du gain vient de 2021 (+144 %) et 2023 (+38 %) — les
   années de mania de funding sur les alt-perps. Une stratégie short high-funding est
   structurellement exposée aux squeezes et aux retournements de régime de funding.
3. **Le P&L est un artefact de convention de funding autant qu'un edge.** Le moteur facture
   `w_t · f_t` alors que la position ouverte à la clôture de t paie en réalité `f_{t+1}`. Avec un
   signal décalé d'1 jour mais un funding fortement autocorrélé (autocorr. lag-1 médiane par
   symbole : 0.598 en brut, 0.963 sur le lissage 7 j), le backtest « choisit » en partie
   le funding déjà connu qu'il va encaisser. En refacturant le funding économiquement (`f_{t+1}`),
   E08 tombe à Sharpe 0.933 / t 2.23 / maxDD 0.537 (toujours NO-GO). S'ajoutent des anomalies de
   données (funding brut jusqu'à ±38 %/jour, 4 % des jours-univers > 0.3 %/j), un coût de 6 bps
   optimiste pour des alt-perps stressés, et un univers top-50 mouvant (min 34 noms).

## Livrables
`approaches/a2_porteur/` : `src/` (data, signals, evaluate), `tests/` (20 tests verts dont
no-lookahead et causalité funding ≤ t−1), `preregister.py`, `trials.jsonl` (14 essais, chaîne
valide), `run.py`, `README.md`. Sortie : `reports/A2.json`. Repro : `"$PY" -m approaches.a2_porteur.run`.
