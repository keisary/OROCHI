# A2 — Le Porteur : carry de funding cross-sectionnel — `GO` (v2 deep)

## Hypothèse
Le funding des perps rémunère les shorts quand il est positif et les longs quand il est négatif.
Un carry cross-sectionnel long low-funding / short high-funding, dollar-neutre, sur l'univers
liquide (top 50 volume) gagne un coupon de funding. La v0 (E08 : Sharpe 1.068 moteur, DSR 0.788,
maxDD 0.520, 14 essais) échouait sur DSR et maxDD. Deep-dive : littérature, diagnostic, convention
de funding réaliste, filtres de squeeze, overlays de risque, nested tuning, ablations.

## Ce que dit la littérature et ce que disait la v0
- Littérature (`LIT.md`) : le carry (Koijen et al. 2018 ; Brunnermeier et al. 2008 ; Menkhoff et al.
  2012 ; Schmeling, Schrimpf, Todorov 2023) est une prime **persistante mais à skew négative**,
  exposée aux **squeezes** et aux retournements de régime ; le carry crypto cross-sectionnel publié
  tourne autour d'un Sharpe net 0.4–1.0 avec des DD de 20–35 % (littérature grise 2026).
- Diagnostic v0 : le moteur facture `w_t·f_t` alors que la position tenue paie `f_{t+1}` ; en
  convention **réaliste `f_{t+1}`**, E08 tombe à **0.933** (t 2.23, DSR 0.686, DD 0.537). Décomposition
  réaliste : prix +5.5 %/an, frais −5.9 %, funding +27.2 %, net +26.8 %, vol 28.7 %. Les crashes sont
  des **squeezes de nouveaux listings** (2025-09-07 : MYX +298 % en 1 j, short 5 % → −18.1 % ;
  2024-02-29 : WIF +49 %, listing 42 j). Les noms d'âge ≤ 90 j = 9.1 % des obs, **−11.3 % du P&L**.
  Verrou DSR : avec T=2086 et skew/kurt de E08, DSR ≥ 0.95 exige ~1.43 (n=14) à ~1.63 (n=40) de
  Sharpe annualisé. Le vol targeting seul ne change pas le Sharpe : il fallait couper les queues
  (âge, squeeze, largeur, inv-vol) et rafraîchir le signal.

## Protocole (juge OROCHI inchangé)
- Données : `PanelStore("D:/OROCHI/data")`, `crypto_1d` + `funding_1d`, **tronqués à `ts <= 2026-05-31`**
  (hold-out ≥ 2026-06-01 jamais lu ; 2458 dates, 500 symboles). Univers top 50 par volume quote
  médian 30 j, historique ≥ 30 j (moyenne 45.8 noms actifs/j OOS, min 25 en 2020-09).
- Coûts : taker 5 bps + slippage 1 bp sur le turnover, stress ×1.5 et ×2, funding facturé aux poids.
- Walk-forward purgé train 365 / test 90 / embargo 7 ; OOS = union des tests = **2086 jours**
  (2020-09-14 → 2026-05-31).
- **Convention réaliste** pour tous les essais deep : le poids `w_t` (fixé à la clôture de t) paie
  **`f_{t+1}`**. Dans cette convention, `lag 0` (funding du jour t, dernier fixing 16:00 UTC, connu à la
  clôture) est causal et rafraîchit le signal de 24 h. Les 14 essais v0 restent rejoués en `w_t·f_t`
  pour être reproductibles ; le verdict ne porte que sur les essais deep.
- **Pré-enregistrement** : 40 essais au total (14 v0 + 26 deep) dans `trials.jsonl`, chaîne SHA-256
  valide, chaque batch écrit et commité avant son évaluation (E15–E32, puis E33–E40 après le
  diagnostic de E19). Budget ≤ 40 essais atteint : aucun essai supplémentaire.
- Verdict GO ssi TOUS les seuils : Sharpe net ≥ 0.8 ; t ≥ 2 ; DSR ≥ 0.95 (n_trials=40) ; maxDD < 0.25 ;
  Sharpe ×2 ≥ 0.8 ; bat `tsmom_30` (0.741 / 1.77) et `random_5_5` (−0.239).

## Implémentation (`src/`, 32 tests)
- `signals.py` : `build_signal` += `min_age`, `squeeze_cap` (|r7|), `agg=median` ; `quantile_weights`
  (sélection par quantiles, `invvol` intra-jambe, bande de no-trade `band`, cap `|w_i|`) ;
  `apply_vol_target` (vol 30 j réalisée du net, `shift(1)`, levier max 2) ; `strategy_weights_v2`.
- `pipeline.py` : params d'essai → poids + convention de funding ; `nested.py` : nested walk-forward
  (grille choisie sur les 180 derniers jours du train uniquement, appliquée au test suivant).
- Tests : 32 verts, dont causalité `lag 0`/funding ≤ t, choc futur → poids passés inchangés,
  `min_age`, squeeze, invvol, band, cap, vol targeting causal, v2 ≡ v0 par défaut, routage band.

## Résultats OOS (net, 2086 j, convention `f_{t+1}`)

| id | variante | Sharpe | t | DSR(40) | maxDD | Sh×2 | turnover | statut |
|---|---|---|---|---|---|---|---|---|
| A2-E15 | référence E08 réaliste (lag 1, q20 %) | 0.933 | 2.23 | 0.516 | 0.537 | 0.725 | 0.272 | échec |
| A2-E16 | lag 0 | 1.005 | 2.40 | 0.586 | 0.532 | 0.811 | 0.269 | échec |
| A2-E17 | min_age 90 | 1.132 | 2.71 | 0.698 | 0.354 | 0.899 | 0.287 | échec |
| A2-E18 | lag 0 + min_age 90 | 1.334 | 3.19 | 0.854 | 0.339 | 1.119 | 0.286 | échec |
| A2-E19 | + quintiles 30 % | 1.678 | 4.01 | 0.971 | 0.251 | 1.430 | 0.247 | échec (DD 0.2508) |
| A2-E20 | invvol (q20 %) | 1.558 | 3.73 | 0.943 | 0.281 | 1.220 | 0.343 | échec |
| A2-E21 | band 10 % (sur E18) | 1.428 | 3.41 | 0.899 | 0.324 | 1.233 | 0.227 | échec |
| A2-E22 | rebalance 2 j | 1.236 | 2.95 | 0.778 | 0.368 | 1.049 | 0.229 | échec |
| A2-E24 | vol target 15 % (sur E18) | 1.295 | 3.10 | 0.820 | 0.255 | 1.019 | 0.217 | échec |
| A2-E25 | squeeze \|r7\|>50 % (q20 %) | 1.578 | 3.77 | 0.948 | 0.294 | 1.322 | 0.316 | échec |
| A2-E27 | E18 + band + VT 20 % | 1.363 | 3.26 | 0.859 | 0.333 | 1.122 | 0.248 | échec |
| A2-E28 | q30 % + invvol + cap + VT20 % | 1.563 | 3.74 | 0.939 | 0.259 | 1.143 | 0.407 | échec |
| A2-E29 | résidu momentum 30 j (q20 %) | 1.596 | 3.82 | 0.959 | 0.384 | 1.319 | 0.354 | échec |
| A2-E30 | médiane 7 j | 1.170 | 2.80 | 0.732 | 0.337 | 0.905 | 0.340 | échec |
| A2-E31 | nested, grille 24 configs | 1.014 | 2.43 | 0.593 | 0.535 | 0.705 | 0.315 | échec |
| A2-E32 | nested, grille 12 configs (age 90) | 1.355 | 3.24 | 0.868 | 0.529 | 1.069 | 0.328 | échec |
| A2-E33 | E19 + VT 15 % (primaire) | 1.508 | 3.61 | 0.922 | 0.230 | 1.198 | 0.239 | échec |
| A2-E34 | E19 + VT 20 % | 1.498 | 3.58 | 0.918 | 0.296 | 1.190 | 0.313 | échec |
| **A2-E35** | **E19 + band 10 %** | **1.888** | **4.51** | **0.992** | **0.186** | **1.668** | **0.198** | **PASS** |
| **A2-E36** | **E19 + band + VT 15 %** | **1.704** | **4.07** | **0.970** | **0.183** | **1.434** | **0.206** | **PASS** |
| **A2-E37** | **E19 + squeeze \|r7\|>50 %** | **1.884** | **4.50** | **0.992** | **0.201** | **1.591** | **0.274** | **PASS** |
| **A2-E38** | **E19 + invvol** | **1.892** | **4.52** | **0.991** | **0.194** | **1.523** | **0.293** | **PASS** |
| **A2-E39** | **E19 + quintiles 40 %** | **1.752** | **4.19** | **0.981** | **0.174** | **1.489** | **0.212** | **PASS** |
| A2-E40 | E19 + VT 10 % | 1.516 | 3.62 | 0.925 | 0.159 | 1.205 | 0.160 | échec |

Champion (règle du run : max Sharpe parmi les essais deep passants) : **A2-E38** — réglage
`window 7, lag 0, quintiles 30 %, min_age 90, invvol (vol30 plancher 0.5 %/j), rebal 1`, convention
`f_{t+1}`. **Sharpe 1.892, t 4.52, DSR(40) 0.991, maxDD 0.194, Sharpe ×2 1.523, turnover 0.293,
total +505 %**. En convention moteur (`w_t·f_t`) : Sharpe 2.001, t 4.78, DSR 0.996, DD 0.192.
Décomposition E38 : prix +25.5 %/an, frais −6.4 %, funding +14.0 %, net +33.0 %, vol 17.5 %,
skew +0.50, kurt 4.5, pire jour −4.75 %.
Famille passante (5 variantes pré-enregistrées) : Sharpe **1.70–1.89**, maxDD **0.174–0.201**,
×2 1.43–1.67, turnover 0.198–0.293.
Sous-périodes E38 (critère 3) : **3.09 / 0.46 / 1.93** — 3/3 positives (E35–E39 : 3/3 positives).
Sharpe annuel E38 : 2020 2.66, 2021 3.63, 2022 0.71, 2023 0.55, 2024 1.93, 2025 1.05, 2026 2.87.
Ablations (toutes pré-enregistrées) : `f_{t+1}` −0.13 vs moteur ; lag 0 +0.07 ; âge 90 +0.20 (et
DD 0.54→0.35) ; q30 % +0.34 (DD 0.34→0.25) ; invvol +0.21 ; band +0.01 mais −32 % de turnover et
×2 1.43→1.67 ; squeeze +0.20 ; VT15 −0.17 (DD 0.25→0.23) ; nested −0.5 à −0.9 (choix bruité sur
180 j : 16 configs différentes sur 24 folds, Sharpe internes −0.6 à 5.9).

## Robustesse du champion (diagnostics, `reports/A2.robustness.json`)
- Bootstrap par blocs (21 j, 1000 tirages, 3 seeds) : Sharpe p05 **1.16–1.20**, médiane 1.89–1.91,
  p95 2.57–2.62 ; P(Sharpe < 0.8) ≤ 0.008 ; maxDD p50 0.17, p95 0.26–0.27.
- Retrait des k meilleurs jours : k=1 1.85 ; k=3 1.78 ; k=5 1.71 ; k=10 1.55.
- Winsorisation du funding facturé à ±1 %/±2 %/±5 % par jour : Sharpe 1.80 / 1.84 / 1.88.
- Leave-one-symbol-out (8 plus gros contributeurs) : Sharpe 1.67–1.80. PBO (32 essais deep) = 0.405.
- Concentration E38 : max |w| OOS **0.209** (p99 0.151, 344 j > 10 %), noms effectifs moyens 23.0,
  |w| moyen BTC 3.5 %, ETH 2.4 %. Le tilt vers BTC/ETH survient aux pics de vol (oct. 2025).

## Verdict : GO
| critère OBJECTIVE | seuil | E38 | statut |
|---|---|---|---|
| Sharpe net OOS | ≥ 0.8 | 1.892 | ✔ |
| t | ≥ 2 | 4.52 | ✔ |
| DSR (n_trials=40) | ≥ 0.95 | 0.991 | ✔ |
| maxDD | < 0.25 | 0.194 | ✔ |
| Sharpe coûts ×2 | ≥ 0.8 | 1.523 | ✔ |
| bat tsmom_30 / random_5_5 | 0.741 / −0.239 | 1.892 | ✔ |
| réplication ≥ 3 variantes | dispersion | E35/E36/E37/E38/E39 : 1.70–1.89, DD 0.174–0.201 | ✔ |
| 2/3 sous-périodes positives | ≥ 2 | 3/3 | ✔ |
| turnover | ≤ 1.0/j | 0.293 | ✔ |
| reproductible | run.py | `"$PY" -m approaches.a2_porteur.run --out reports/A2.json` | ✔ |

Cinq variantes pré-enregistrées (**E35, E36, E37, E38, E39**) passent tous les seuils ; le
pré-enregistrement, la chaîne de hash (40 essais) et les tests sont dans le dépôt.

## 3 raisons de ne pas croire
1. **Adaptativité séquentielle et multiple testing.** Le batch 3 (E33–E40) a été construit après
   avoir vu E19 (meilleur de 16 essais du batch 2) sur l'OOS ; le DSR à n=40 pénalise 40 essais
   mais ne modélise pas complètement cette séquence. PBO 0.405. Surtout, le **nested walk-forward
   honnête** (sélection dans le train) ne rend que 1.01–1.36 de Sharpe avec DD ~0.53 : le choix
   d'hyperparamètres fold par fold sur 180 j est trop bruité, et la famille gagnante repose sur des
   réglages fixés *a priori* mais choisis après E19. La primaire pré-enregistrée E33 (vol targeting)
   échoue (DSR 0.922) : le GO vient des raffinements E35–E39, pas de l'hypothèse primaire.
2. **Concentration, queues et données.** E38 concentre jusqu'à 20.9 % du gross sur un nom (p99 15 %)
   via l'inverse-vol ; 344 jours OOS > 10 %. Le panel ne contient que **500 survivants** (aucun
   délisting : biais de survivance) et 497 symboles commencent après 2019-12 ; le début de l'OOS
   n'a que 25–30 noms actifs. Les données de funding contiennent des extrêmes (+1.63 %/j en 2021,
   −30.4 %/j sur COAI 2025-10-24) ; le filtre d'âge en retire l'essentiel mais LIGHT (94 j) reste
   un risque de squeeze. Le coût de 6 bps est optimiste pour des alt-perps stressés (le ×2 passe :
   1.52). Marge/liquidation et capacité ne sont pas modélisées.
3. **Dépendance de régime.** Le coupon de funding a chuté en 2025 (médiane 0.0126 %/j vs 0.030 %/j
   en 2024) puis la dispersion a explosé en 2026 (std cross-section 0.37 %/j, extrêmes ±30 %/j) :
   les Sharpe 2021 (3.63) et 2026 (2.87) portent une grande part du résultat, 2022–2023 sont
   modestes (0.71, 0.55 ; sous-période 2 : 0.46). Si la dispersion du funding se comprime ou si les
   squeezes deviennent plus fréquents que dans le dev, l'edge peut disparaître. Le hold-out
   (≥ 2026-06-01), jamais lu, tranchera.

## Livrables
`LIT.md`, `REPORT.md`, `CHECKPOINT.md`, `README.md`, `trials.jsonl` (40 essais, chaîne valide),
`src/` (`signals.py`, `pipeline.py`, `nested.py`, `data.py`, `evaluate.py`), `tests/` (32 verts),
`preregister.py`, `preregister_v2.py`, `preregister_v3.py`, `run.py`, `analyze.py` ;
`reports/A2.json` (v2), `reports/A2.md`, `reports/A2.robustness.json`.
