# DUKA1H — Pré-enregistrement (figé avant toute évaluation nette)

Date UTC : 2026-12-23. Worktree `D:/OROCHI/.worktrees/duka1h_deep`, branche `deep/duka1h`.
DEV **2015-01-01 → 2020-12-31** uniquement. **HOLDOUT 2021-01-01 → 2026-12-18 jamais lu**
(aucune feature, aucun label, aucune évaluation). Le panel `duka_1h` est tronqué à
`ts <= 2020-12-31 23:59:59Z` dès la lecture (`load_dev_panel` lève une erreur si une
date > DEV_END apparaît).

## 1. Données et nettoyage (pré-enregistré)

- Source : `PanelStore("D:/OROCHI/data").read_panel("duka_1h", end="2020-12-31")`
  (93 instruments au total, **79 présents en DEV** ; les 14 autres — ADAUSD, BCHUSD,
  LNKUSD, XLMUSD, VOL.IDXUSD, XAG/XAU croisés, XPD, XPT — ne commencent qu'en 2021+ et
  sont donc absents de DEV par construction).
- Grille horaire : union des timestamps du panel (42 549 heures en DEV, UTC). Un
  instrument absent d'une heure a un rendement 0 sur cette heure (close ffillé).
- Nettoyage par barre (causal, aucune donnée future) : une barre est **valide** si
  OHLC finis, > 0, high ≥ low, high ≥ max(open,close)·(1−1e-6),
  low ≤ min(open,close)·(1+1e-6), high/low − 1 ≤ 50 %. Puis filtre de saut :
  |close / dernier close valide − 1| ≤ 20 % ; après 3 rejets consécutifs on ré-ancre
  sur le close courant (même règle que le chantier DUKA daily). Barre invalide →
  `close_clean = NaN`, ffillé pour les rendements (rendement 0 sur la barre), aucun
  nouveau poids n'est pris sur une barre invalide.
- **Spread proxy (coût)** : pour chaque instrument, `spread_bps_i` = **médiane sur DEV
  (2015-2020)** de `spread/close × 1e4` dans `duka_1d` (panel daily, lu jusqu'à
  `end="2020-12-31"` — pas de fenêtre 2019-2021 qui mordrait sur le hold-out).
  `XAGAUD` n'a pas de spread daily en DEV (1d commence en 2024) → **exclu** de
  l'univers tradable (769 barres 1h seulement). Univers tradable = **78 instruments**.
- **Coût par jambe** : `c_i = 0.5 × spread_bps_i + 0.5 bp` (demi-spread proxy +
  slippage). Coût horaire = `Σ_i |w_i,h − w_i,h−1| × c_i / 1e4` (w=0 avant la
  première barre). **Stress ×2** : les deux composantes sont doublées (`2·c_i`).
  Pas de funding (données spot/CFD sans funding).
- Session de chaque instrument (heure locale, `zoneinfo` via pandas) :
  - Indices US (USA500, USA30, USATECH, USSC2000) : America/New_York, 09:00-16:00
    (barres 09:00..15:00 ; open de la barre 09:00 = 09:00 ET, close de la barre 15:00
    = 16:00 ET). 2015-2018 : cotation ~02:00-16:00 ET (15 barres/j) ; 2019-2020 :
    ~23 h/j. Seules les sessions **complètes** (toutes les heures 09..15 présentes)
    sont utilisées.
  - Allemagne/France/UE/Espagne/Italie : Europe/Berlin 09:00-18:00 (barres 09..17) ;
    Suisse : Europe/Zurich 09:00-18:00 ; UK : Europe/London 08:00-17:00 (barres 8..16) ;
    Japon : Asia/Tokyo 09:00-16:00 (barres 9..15) ; Hong Kong : Asia/Hong_Kong
    09:00-17:00 (barres 9..16) ; Australie : Australia/Sydney 10:00-17:00 (barres 10..16).
- **Overnight** (par instrument, fenêtre de séance) : de la clôture de la séance t
  (fin de la barre de clôture) à l'ouverture de la séance suivante t+1 (début de la
  barre d'ouverture) ; poids sur toutes les barres dont le timestamp T vérifie
  `end_ts(t) ≤ T < start_ts(t+1)`. **Intraday** : barres `start_ts(t) ≤ T < end_ts(t)`.
  Seules les paires de séances complètes consécutives sont tradées.
- **Ancre quotidienne** (TSMOM / XSMOM) : clôture de la dernière barre de la séance
  pour les indices ; pour le FX (24 h), clôture de la barre 21:00 UTC (= prix 22:00
  UTC). Le poids décidé à l'ancre s'applique des barres `≥ ancre` jusqu'à l'ancre
  suivante (détention ~24 h). Un signal n'utilise que des closes d'ancre ≤ ancre
  courante (décalage d'au moins 1 barre).
- FX : les paires à 6 lettres (EURUSD, USDJPY, …), **47 paires** en DEV. Majeurs
  (10) : EURUSD, USDJPY, GBPUSD, AUDUSD, USDCHF, USDCAD, NZDUSD, EURGBP, EURJPY,
  GBPJPY.
  *Erratum 2026-12-23 (avant tout run évalué)* : la première rédaction comptait
  « 53 paires à 6 lettres » ; ce filtre attrapait aussi 4 paires crypto
  (BTCUSD, ETHUSD, LTCUSD, TRXUSD) et les métaux XAUUSD/XAGUSD. L'univers FX est
  corrigé en **47 paires** (deux codes de devises). Aucun seuil, aucune hypothèse,
  aucun essai n'est modifié.
- Indices (14) : USA500, USA30, USATECH, USSC2000, DEU, FRA, GBR, JPN, HKG, AUS,
  CHE, EUS, ESP, ITA (.IDX*). Panier US = USA500, USA30, USATECH, USSC2000.

## 2. Juge (identique pour tous les essais)

- Rendements **agrégés au jour UTC** : `r_net(j) = Σ_{h dans le jour UTC j} (Σ_i w_i,h·r_i,h − coût_h)`.
  Série quotidienne sur **tous les jours calendaires** 2015-01-01 → 2020-12-31
  (**2 192 jours**, jours sans position = 0). C'est conservateur (les week-ends/0
  diluent le Sharpe d'un facteur ≈ 0,83 vs jours de bourse seuls).
- Sharpe = `mean/std(ddof=1) × √252` ; t = t de Student de la moyenne ; maxDD sur
  l'équité cumulée des rendements nets quotidiens ; **turnover** = moyenne sur les
  2 192 jours de `Σ_h Σ_i |Δw_i,h|` (par jour UTC) ; Sharpe ×2 = même série avec
  coûts ×2 ; DSR = `socle.backtest.metrics.deflated_sharpe_ratio` avec
  **n_trials = 139 (cumul projet) + 23 (cet essai-ci) = 162** pour tous les essais ;
  sous-périodes 2015-2016, 2017-2018, 2019-2020 (positif = Sharpe net > 0).
- Seuils de survie (tous requis) : Sharpe net ≥ 0,80 ; t ≥ 2 ; DSR(162) ≥ 0,95 ;
  maxDD < 0,25 ; Sharpe ×2 ≥ 0,80 ; turnover ≤ 1,0/j ; ≥ 2/3 sous-périodes positives ;
  bat les baselines E01 (buy&hold USA500) et E02 (TSMOM 12 m daily).
  (À n_trials = 162 et T = 2 192, le DSR ≥ 0,95 exige un Sharpe net ≈ 1,5 — verrou
  arithmétique à rappeler dans le rapport.)
- **Baselines pré-enregistrées** : E01 buy&hold USA500 (long 1,0 continu, un seul
  aller) ; E02 TSMOM 12 m daily (14 indices, signe du rendement 252 ancres, poids
  signe/n_actifs, rebalancement quotidien à l'ancre, coûts) ; E03 TSMOM 12 m daily
  sur les 78 instruments tradables.
- **Nested walk-forward** (E11 seulement) : rolling train 252 j / test 63 j /
  embargo 0 sur les séries nettes quotidiennes (`purged_splits`), choix dans le train
  du config au Sharpe train max parmi {E04, E05, E06, E09}, appliqué tel quel au test.
  Aucun choix sur le test ; les autres essais sont des règles fixes sans apprentissage.
- **Vol targeting** (E10 seulement) : EWMA λ=0,94 des rendements bruts quotidiens
  passés de la stratégie, vol annualisée ×√252, `k_t = clip(10 % / vol_t, 0, 2)`
  (plancher de vol 4 %), appliqué aux poids à partir du jour suivant, recalculé à
  chaque jour, uniquement sur données passées.
- Aucun seed (règles déterministes) ; la réplication est assurée par ≥ 3 variantes
  pré-enregistrées par famille (dispersion min/max rapportée).

## 3. Essais pré-enregistrés (23 ; tous évalués sur DEV seule)

| id | hypothèse | config | params |
|---|---|---|---|
| E01 | baseline | buy&hold USA500 | long 1,0 continu |
| E02 | baseline | TSMOM 12 m indices | 14 indices, k=252 ancres, w=signe/n, quotidien |
| E03 | baseline | TSMOM 12 m tous | 78 instr., k=252 ancres, w=signe/n, quotidien |
| E04 | H1 overnight | long overnight panier US, expo 1,0 | 4 indices, fenêtre 16:00→09:00 ET |
| E05 | H1 overnight | long overnight panier US, expo 0,5 | idem, ×0,5 (turnover ≈1,0/j) |
| E06 | H1 overnight | long overnight 14 indices, expo 0,5 | 14 indices, fenêtres locales |
| E07 | H1 overnight | long overnight + short intraday panier US | expo 1,0 chaque jambe (turnover ≈4/j) |
| E08 | H1 overnight | long overnight conditionnel | panier US, expo 0,5, seulement si intraday(t) < 0 |
| E09 | H1 overnight | long overnight + filtre tendance | panier US, expo 0,5, close > SMA200(ancres) par instrument |
| E10 | H1 + risque | long overnight 14 indices + vol target 10 % | expo 0,5, EWMA 0,94, cap 2× |
| E11 | H1 nested | sélection nested WF parmi {E04,E05,E06,E09} | train 252 / test 63 / embargo 0 |
| E12 | H2 Gao | momentum intraday 1h panier US, long/short | signe(09:00-10:00 ET) → last hour 15:00-16:00 ET, expo 1,0 |
| E13 | H2 Gao | idem long-only | seulement si first-hour > 0, expo 1,0 |
| E14 | H2 session | momentum ouverture Londres FX majeurs | signe(06:00-08:00 UTC) → 08:00-16:00 UTC, expo 1,0 |
| E15 | H2 session | momentum ouverture NY FX majeurs | signe(12:00-14:00 UTC) → 14:00-20:00 UTC, expo 1,0 |
| E16 | H3 TSMOM | TSMOM FX 24 h | 53 paires, k=1 ancre, hold 24 h, expo 1,0 |
| E17 | H3 TSMOM | TSMOM FX 120 h | 53 paires, k=5 ancres, hold 24 h, expo 1,0 |
| E18 | H3 TSMOM | TSMOM indices 120 h | 14 indices, k=5 ancres, hold 24 h, expo 1,0 |
| E19 | H3 reversal | reversal FX 24 h | 53 paires, −signe(k=1 ancre), hold 24 h, expo 1,0 |
| E20 | H4 cross-section | XSMOM indices 5 j hebdo | 14 indices, top3/bottom3, poids 1/3, rebal. 5 ancres |
| E21 | H4 cross-section | XSMOM FX 21 j hebdo | 53 paires, top10/bottom10, poids 1/10, rebal. 5 ancres |
| E22 | H5 autre | short gap week-end FX majeurs | 10 majeurs, −1/10 sur la 1re barre après le week-end |
| E23 | H5 autre | overnight long XAUUSD | fenêtre ET 16:00→09:00, expo 1,0 |

Notes : dans chaque panier overnight, le poids est `expo × mask_i / Σ_j mask_j` (gross
= expo, égal-pondéré parmi les instruments actifs) ; idem pour les signaux (weight
`expo × s_i / Σ_j |s_j|` actifs). Pour E07, `w = expo·on/Σon − expo·intra/Σintra`.
Les essais E04-E13 partagent le même panier US (USSC2000 présent dès 2019) ; avant
2019 le panier US actif est de 3.

## 4. Décision

GO si et seulement si **tous** les seuils de la section 2 passent pour un essai
(l'essai candidat principal a priori est **E05**, l'overnight US à turnover 1,0/j,
pas le meilleur après coup). Sinon chantier « non concluant » : rapport avec chiffres,
ablations, ce qui est bon pour le composite. Budget : ≤ 40 essais pré-enregistrés
(23 prévus ici) ou 2 jours.
