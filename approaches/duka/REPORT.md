# DUKA — Trend multi-actifs (Dukascopy 1d) — Rapport d'évaluation

## Verdict : **NO-GO** (non concluant)

Évalué sur **DEV 2003-05-04 → 2018-12-31 uniquement** (hold-out 2019-01-01 → 2026-12-19
jamais lu). **n_trials = 138** = 115 cumul projet + **23 essais DUKA** pré-enregistrés
(`approaches/duka/trials.jsonl`, chaîne SHA-256 vérifiée ; DSR déflaté avec n_trials=138).
Candidat principal **a priori : DUKA-E03** (V1 multi-horizons + vol targeting), pas le
meilleur après coup. **6 seuils sur 6 échoués** (Sharpe, t, DSR, maxDD, ×2) sauf turnover.

## Hypothèse
Le trend time-series (Moskowitz-Ooi-Pedersen 2012 ; Hurst-Ooi-Pedersen 2017) est une prime
lente et diversifiée qui a échoué en crypto (A3 : brut 1,02, net 0,55, turnover 0,54/j,
coûts 6 bps). Sur un panel multi-actifs à coûts 5-20× plus bas (spreads médians 0,8-9,9 bps)
et 15,7 ans de DEV (2008, 2011-2013, 2014, 2015), un TSMOM multi-horizons vol-targeté
devrait atteindre un Sharpe net ≥ 0,8 avec maxDD < 0,25.

## Protocole (pré-enregistré, `PREREGISTRATION.md`)
- **Données** : `duka_1d`, DEV seule, 5400 dates, 77 symboles. Nettoyage par barre :
  OHLC cohérent, range ≤ 50 %, spread ∈ [0, 200 bps], |ask/close−1| ≤ 2 %, |saut| ≤ 20 %
  (ré-ancrage après 3 rejets). Prints corrompus confirmés : USDZAR 2003 (échelles 9/33),
  sentinelle 1.2738 le 2010-10-01 sur USDDKK/USDHKD/USDMXN, spreads négatifs ITA/EUS/ESP.
- **Univers (filtre de coût)** : écran DEV `n_valid ≥ 500`, `invalid_frac ≤ 1 %`, spread
  médian ≤ 10 bps, vol 4-40 % → **48 instruments** : **36 FX**, 9 indices (USA30, USA500,
  USATECH, FRA, DEU, GBR, CHE, JPN, HKG), 1 métal (XAU), 2 énergies (LIGHT, BRENT),
  **0 obligation** (BUND : 680 barres, vol 1,8 % → exclue ; UKGILT/USTBOND trop courts).
  Filtre causal quotidien : barre valide, ≥ 253 barres, spread médian glissant 252 j ≤ 10 bps.
  Actifs éligibles : 13 en 2005, 26 en 2010, 43 en 2018 (moyenne 29,8).
- **Coûts** : Σ|Δw_t|·(0,5·spread_bps_t + 0,5 bp)/10⁴, spread du jour t, pas de funding ;
  stress ×2 (demi-spread et slippage doublés).
- **Signaux** : rendements 1/5/21/63/126/252 j ; V1 = moyenne des signes {5,21,63,126,252} ;
  vol EWMA 63 j (plancher 4 %, plafond 80 %) ; poids ∝ score/σ, échelle k_t pour vol
  ex-ante 10 % via covariance 63 j, plafond |w_i| ≤ 8 %, brut ≤ 3×, bande 0,5/50.
- **Moteur** : poids à la clôture de t, rendement t→t+1, Sharpe ×√252 (brief ; le panel a
  344,8 barres/an, soit une vol réelle ~17 % plus haute que l'annualisation √252).
- **Walk-forward purgé** : train 756 / test 252 / embargo 5 pour le nested (E18) et la
  sélection d'hyperparamètres ; le reste est sans apprentissage (règles fixes).

## Chiffres (DEV, net sauf mention, 5400 dates)

| id | config | Sharpe | t | DSR(138) | maxDD | Sh×2 | turnover | Sh brut | coût %/an | sous-pér. + |
|---|---|---|---|---|---|---|---|---|---|---|
| E01 | baseline TSMOM 12 m (252 j) | −0,115 | −0,53 | 0,001 | 0,268 | −0,225 | 0,114 | −0,005 | 0,77 | 1/3 |
| E02 | equal-weight long-only | 0,132 | 0,61 | 0,022 | 0,131 | −0,072 | 0,096 | 0,337 | 0,66 | 3/3 |
| **E03** | **V1 multi-horizons signe (candidat)** | **−0,482** | **−2,23** | **0,000** | **0,557** | **−0,852** | 0,404 | −0,112 | 2,60 | **0/3** |
| E04 | V2 z-score continu | −0,478 | −2,21 | 0,000 | 0,560 | −0,797 | 0,357 | −0,159 | 2,29 | 0/3 |
| E05 | V3 stop-loss 21 j / 10 % | −0,487 | −2,25 | 0,000 | 0,560 | −0,857 | 0,404 | −0,117 | 2,60 | 0/3 |
| E06 | V4 dollar-neutre transverse | −0,587 | −2,72 | 0,000 | 0,550 | −1,006 | 0,382 | −0,167 | 2,46 | 0/3 |
| E07 | V5 hebdo (5 dates) | −0,333 | −1,54 | 0,000 | 0,441 | −0,500 | 0,181 | −0,165 | 1,20 | 0/3 |
| E08 | V6 vol cible 8 % | −0,490 | −2,27 | 0,000 | 0,529 | −0,894 | 0,408 | −0,086 | 2,62 | 0/3 |
| E15 | ablation lents {63,126,252} | −0,123 | −0,57 | 0,001 | 0,248 | −0,298 | 0,190 | 0,052 | 1,27 | 0/3 |
| E18 | V7 nested (12 configs, WF purgé) | −0,254 | −1,09 | 0,000 | 0,435 | −0,455 | 0,236 | — | — | 1/3 |
| E19 | V8 non-FX, multi-horizons | −0,075 | −0,35 | 0,001 | 0,116 | −0,182 | 0,039 | 0,032 | 0,26 | 0/3 |
| E20 | V9 weekday (lun-ven) | −0,317 | −1,27 | 0,000 | 0,373 | −0,673 | 0,407 | 0,040 | 2,67 | 0/3 |
| E21 | V10 XSMOM 12 m terciles, mensuel | 0,088 | 0,41 | 0,013 | 0,248 | 0,054 | 0,032 | 0,121 | 0,26 | 2/3 |
| E22 | V11 lents + mensuel, bande 1/50 | 0,085 | 0,39 | 0,012 | 0,248 | 0,046 | 0,039 | 0,124 | 0,31 | 2/3 |
| E23 | V12 non-FX + lents + mensuel | **0,338** | 1,56 | 0,142 | 0,068 | 0,327 | 0,004 | 0,348 | 0,03 | 3/3 |

Dispersion des variantes pré-enregistrées V2-V6 (E04-E08) : Sharpe **−0,587 à −0,333**
(étendue 0,254). Le seuil DSR(138) exige un Sharpe net ≈ 0,95-1,0 (T = 5400) : aucun essai
n'en approche. Même la baseline `tsmom_30` crypto (S0 : 0,741) et `equal_weight` (0,132) ne
sont pas battues. PBO = 0,000 sur les 22 essais non-nested, mais la matrice est dominée par
des variantes de la même famille en échec — ce 0 ne valide rien.

## Ablations (E09-E17, composant par composant)
- **Bande / turnover** : sans bande E12 −0,521 (turn 0,448) vs V1 −0,482 (0,404) ; la bande
  0,5/50 ne suffit pas car k_t (covariance 63 j) fluctue chaque jour. E22 (mensuel + bande
  1/50) fait tomber le turnover à 0,039 et les coûts de 2,60 à 0,31 %/an.
- **Vol targeting** : sans vol targeting temporel (k constant = médiane V1) E09 −0,432
  (gross −0,126, DD 0,557) : le vol targeting ne change pas le Sharpe et ne sauve pas le DD
  quand le signal est mauvais. Sans corrélations E10 −0,394.
- **Plafond** : sans cap par instrument E11 −0,632, DD 0,679 (concentration sur FX basse vol).
- **Horizons** : retirer 252 (E13 −0,584) ou 63 (E14 −0,544) empire ; lents seuls E15 −0,123
  (gross +0,052) ; courts seuls E16 −0,878 (gross −0,244) ; ajouter 1 j E17 −0,893. Les
  horizons 5/21 j sont **négatifs** sur ce panel (reversal court terme) et empoisonnent V1.
- **Nested E18** : la sélection dans le train choisit surtout bande 1,0 + hebdo ; OOS
  −0,254, 1/3 sous-périodes → le tuning ne crée pas de signal.
- **Battre les coûts** : E22/E21 (turnover 0,03) sont les seuls positifs (+0,08) mais leur
  brut (0,12) plafonne ; E23 (non-FX lents mensuels) monte à 0,338 brut 0,348.

## Diagnostic : pourquoi le trend multi-actifs échoue ici
1. **L'univers filtré est FX à 75 %** (36/48) et les classes qui portent le trend en
   littérature manquent : 0 obligation, 1 métal, 2 énergies, 9 indices (à partir de 2012).
   Sur 2003-2018, le TSMOM 12 m brut rend ≈ 0 sur les FX (majors −0,10, crosses −0,13),
   +0,19 sur les indices, +0,20 XAU, +0,20 pétrole. Le trend n'est pas absent, il est trop
   étroit et arrive trop tard (indices 2012+).
2. **Le coût du bruit** : V1 brut −0,11 mais turnover 0,40/j → 2,6 %/an de frais → net
   −0,48. Le stop, le z-score, le dollar-neutre ou le vol targeting ne corrigent ni le signal
   ni le turnover ; seul le passage mensuel (E22) sauve les frais, sans créer d'alpha.
3. **Le signal court terme est un reversal** : signe(r_1) brut −0,46, signe(r_5) −0,31,
   signe(r_21) −0,23 (Sharpe ×√252). Les combinaisons multi-horizons héritées de MOP/Hurst
   qui incluent 1-6 mois sont donc structurellement perdantes sur ce panel ; les horizons
   ≥ 12 mois sont plats (−0,02 à −0,06).
4. **Le verrou DSR est arithmétique** : à n_trials = 138 et T = 5400, il faut un Sharpe net
   ≈ 0,95-1,0 ; le meilleur cas E23 (0,338, t 1,56) reste à 0,6 de Sharpe, et son exposition
   est minuscule (vol réalisée 2,4 %, brut moyen 0,22, 18,5 % de rendement total en 15,6 ans,
   XAU seul avant 2010 puis 12 instruments en 2012-2018).

## 3 raisons de ne pas croire ce résultat (dans un sens comme dans l'autre)
1. **Le NO-GO ne condamne pas le trend multi-actifs en général** : notre filtre de coût
   élimine taux, commodités agricoles/industrielles et argent (spreads 10-37 bps, historiques
   courts, prints invalides). C'est un test du trend *sur le sous-ensemble low-cost de
   Dukascopy*, dominé par le FX — pas un test équitable de MOP/Hurst (67 marchés, 1880-2016).
2. **Un GO aurait été suspect pour la même raison inverse** : E23 (0,338) vit sur 9 indices
   + XAU + 2 pétroles à partir de 2012-2013 seulement, avec un maxDD de 6,8 % et une vol
   réalisée 2,4 % (cap 8 % + bande) ; sa fenêtre 2012-2018 est un bull market actions et
   son t de 1,56 n'est pas significatif. E22/E21 (0,085/0,088) sont dans le bruit.
3. **Données et protocole** : panel Dukascopy avec barres week-end (344,8/an), volume proxy
   non fiable, prints corrompus réparés par une règle pré-enregistrée mais discutable
   (ré-ancrage après 3 rejets, saut max 20 %) ; le nettoyage a exclu COPPER, XAG, USDSEK,
   USDTRY, USDCNY… et les obligations. L'annualisation √252 sous-estime la vol réelle de
   17 %. Enfin E19-E23 ont été ajoutés après le round 1 (transparence dans l'addendum) :
   n_trials=138 et DSR recalculé pour tous, ce qui protège du HARKing mais pas du choix des
   diagnostics.

## Ce qu'on garde pour le composite / la suite
- **Brique positive** : trend lent non-FX (E23 : Sharpe 0,34, DD 6,8 %, 3/3 sous-périodes,
  coûts quasi nuls) — à retester sur un univers complet (taux + commodités + indices) et
  sur DEV allongé ; à ne pas déployer seul.
- **Reversal court terme** : signe(r_1) brut −0,46 est fort (contrarien +0,46) mais le
  turnover quotidien et les coûts le tuent probablement ; piste pour un exécution lente.
- **Coûts/turnover** : bande mensuelle + vol EWMA lissée est le seul levier net identifié.
- **Nouvelle donnée** : hold-out 2019-2026 intact, prêt pour un autre chantier ; pas de v1
  DUKA.

## Repro
- `"$PY" -m approaches.duka.run --out reports/DUKA.json` (~23 s).
- `"$PY" -m pytest approaches/duka/tests -q` → 16 tests verts.
- `approaches/duka/src/` (data, signals, portfolio, costs, backtest, evaluate, experiments),
  `trials.jsonl` (23 essais, chaîne valide), `PREREGISTRATION.md`, `LIT.md`, `CHECKPOINT.md`.
