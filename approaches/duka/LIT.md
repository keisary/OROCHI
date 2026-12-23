# DUKA — Trend multi-actifs (time-series momentum) : littérature et diagnostic

Chantier : nouveau panel `duka_1d` (93 instruments CFD/futures Dukascopy : FX, indices, métaux,
commodités, obligations, 2003-05-04 → 2018-12-31 pour DEV ; hold-out 2019+ jamais lu).
Objectif : tester la famille **time-series momentum (TSMOM) multi-actifs** hors crypto, avec
coûts réalistes (spread + slippage) et une couche de risque (vol targeting, plafonds,
corrélations) pour viser Sharpe net ≥ 0,8, t ≥ 2, DSR ≥ 0,95, maxDD < 0,25, ×2 ≥ 0,8.

## 1. Ce que dit la littérature

1. **Moskowitz, Ooi & Pedersen (2012), « Time Series Momentum », JFE 104(2), 228-250.** Sur
   58 futures liquides (1965-2009, 24 marchés), le rendement des 1-12 derniers mois prédit
   positivement le rendement du mois suivant (autocorrélation positive à 1-12 mois, reversal
   au-delà de 24 mois) ; un portefeuille diversifié long/short piloté par le signe du rendement
   12 mois, **vol-scalé**, dégage un Sharpe brut de l'ordre de 0,8-1,0 et des alpha positifs
   contre les facteurs standards. L'effet existe dans **toutes les classes** (FX, indices,
   obligations, commodités, matières premières) et est plus fort sur les marchés liquides.
   Les auteurs insistent sur : (a) le **vol scaling** (position ∝ 1/vol réalisée) qui stabilise
   le risque, (b) la **diversification** multi-actifs, (c) des coûts de transaction faibles
   (futures institutionnels) — la rentabilité nette dépend du turnover.

2. **Hurst, Ooi & Pedersen (2017), « A Century of Evidence on Trend-Following Investing »,
   JPM 44(1), 15-29.** 1880-2016, 67 marchés, combinaison de signaux 1/3/12 mois, vol cible
   10 %, rebalancement mensuel. Le trend-following diversifié a un Sharpe brut proche de 1 sur
   136 ans, positif dans la grande majorité des décennies, avec des **drawdowns longs**
   (2011-2013 notamment) et une performance forte dans les crises (2008, 2014). Les auteurs
   attribuent la robustesse à la diversification et au **vol targeting**, pas à un signal
   unique. Limites : avant 1970 les données sont approximatives, et les coûts/rolls sont
   modélisés simplement.

3. **Baltas & Kosowski (2013/2015), « Momentum Strategies in Futures Markets and
   Trend-Following Funds » ; « Demystifying Time-Series Momentum Strategies ».** Réplication
   sur 100+ futures : le TSMOM 12 mois est le signal le plus robuste ; les combinaisons
   multi-horizons (1-12 mois) améliorent le Sharpe et réduisent le turnover ; les **estimateurs
   de volatilité** (EWMA vs réalisée) et les **corrélations par paires** comptent pour le
   sizing ; les fonds trend-following sont bien répliqués par un TSMOM diversifié. Les coûts
   et le turnover expliquent une grande partie de l'écart brut/net ; les périodes 2011-2013
   (QE, marchés choppy) sont les pires de la décennie.

4. **Fung & Hsieh (2001), « The Risk in Hedge Fund Strategies: Theory and Evidence from Trend
   Followers », RFS 14(2), 313-341.** Le trend-following a un payoff de type **option
   (straddle/lookback)** : positif en marché directionnel, queue gauche limitée, skew positif,
   mais saignée en marché sans tendance. Implication : le trend est un **diversificateur de
   crise** (2008) mais supporte de longues traversées du désert ; un filtre de régime ou une
   réduction de taille en trend baissier peut aider le maxDD.

5. **Asness, Moskowitz & Pedersen (2013), « Value and Momentum Everywhere », JF 68(3),
   929-985.** Le momentum (12-1 mois) existe dans 8 classes d'actifs ; les facteurs momentum
   mondiaux sont corrélés entre classes (composante commune) mais restent fortement
   diversifiants ; le momentum et le value sont négativement corrélés. Pour nous : le
   multi-actifs réduit le bruit idiosyncratique mais **ne supprime pas le facteur commun** —
   en stress, les corrélations montent et la diversification s'effondre (d'où le plafond de
   risque par instrument et le scaling corrélé).

6. **Carry FX : Lustig, Roussanov & Verdelhan (2011), RFS 24(11), 3731-3777 ; Menkhoff,
   Sarno, Schmeling & Schrimpf (2012), JF 67(2), 681-718 ; Brunnermeier, Nagel & Pedersen
   (2008), NBER WP 14473.** Le carry FX est une prime de risque rémunérée par la volatilité
   globale et les **crashs** (skew négative). Le panel Dukascopy n'a **pas de taux courts**
   (impossible de construire le carry forward directement) ; le trend FX est un signal
   distinct, souvent **positif** pendant les épisodes de stress où le carry casse (2008,
   2014-2015). C'est un argument pour le trend comme brique de crise, pas pour le carry.

7. **Vol targeting : Moreira & Muir (2017), JF 72(4), 1611-1644 ; Barroso & Santa-Clara
   (2015), JFE 116(1), 111-128 ; Daniel & Moskowitz (2016), JFE 122(2), 221-247 ; Harvey et
   al. (2018), « The Impact of Volatility Targeting », JPM 45(1), 14-33.** Le vol management
   améliore le Sharpe quand la vol est prévisible et que les rendements ne croissent pas
   proportionnellement à la vol ; il réduit fortement les crashs de momentum actions. Mais
   **Harvey et al. (2018)** montrent que le gain est surtout actions/crédit/commodités et
   **nul ou négatif pour les obligations et le FX** ; pour le trend, réduire l'exposition
   quand la vol monte peut couper les meilleures crises (2008). Attente : le vol targeting
   sert surtout le **maxDD** et la stabilité du risque, pas nécessairement le Sharpe.

8. **Coûts et multiple testing : Frazzini, Israel & Moskowitz (2018), « Trading Costs » ;
   Novy-Marx & Velikov (2016), RFS 29(1), 1-35 ; Bailey & López de Prado (2014), « The
   Deflated Sharpe Ratio », JPM 40(5), 94-107 ; Harvey, Liu & Zhu (2016), RFS 29(1), 5-68.**
   Les coûts réels (spread + impact) sont plus faibles que les hypothèses naïves pour les
   grandes capitalisations, mais **dominent les stratégies à fort turnover** ; le turnover
   est le premier levier net. Sur Dukascopy notre univers filtré a des spreads médians de
   0,6-10 bps par unité d'aller-retour (demi-spread facturé), donc un coût de ~1-3 bps par
   unité de turnover + 0,5 bp de slippage : 5-20× moins cher que le crypto 1d (6 bps). Le DSR
   avec n_trials = 115 (cumul projet) + nouveaux essais impose un Sharpe net de l'ordre de
   1,1-1,4 sur 15 ans — c'est le verrou arithmétique principal.

## 2. Où l'effet existe, quand il échoue, hyperparamètres typiques

- **Existe** : paniers larges (30-100 instruments), marchés liquides, horizons 1-12 mois,
  pondération inverse-vol, rééquilibrage lent (mensuel/hebdo ou bande de non-trading),
  diversification entre classes peu corrélées (FX, taux, indices, commodités).
- **Échoue** : (a) marchés **choppy/range** sans tendance persistante (2011-2013, 2015-2016
  pour une partie du FX) ; (b) **retournements brutaux** (SNB 2015, Brexit, flash crash) où
  le stop/vol targeting vend au pire ; (c) **corrélations en stress** qui annulent la
  diversification ; (d) **coûts** si turnover élevé ; (e) **crowding** / QE et flux
  acheteurs de vol ; (f) horizons trop courts (bruit, turnover) ou trop longs (réaction
  tardive aux retournements).
- **Hyperparamètres typiques** : lookback 3-12 mois (12 mois dominant), signe ou z-score
  continu, combinaison 1/3/12 mois (Hurst et al. : 1/3/12 ; Baltas : 1-12), vol EWMA
  span 20-120 j (ou réalisée 60 j), cible de vol 10-15 % annualisée pour un panier
  diversifié, rebalancement quotidien avec bande ou hebdo/mensuel, plafond par actif
  ~5-10 % du brut, dollar-neutre ou non selon la classe.

## 3. Diagnostic : pourquoi le trend multi-actifs est un candidat (et pourquoi la v0 crypto a échoué)

La v0 crypto (A3, LSTM sur perps) a produit un Sharpe **brut ≈ 1,02** mais **net 0,55** avec
un turnover de 0,54/jour, un maxDD de 45 % et un DSR de 0,788 : le signal court-terme existe
un peu mais les coûts (6 bps/unité) et le bruit crypto le détruisent. C'est exactement ce que
dit la littérature : le trend est une prime **lente, diversifiée, à faible turnover**, pas un
signal rapide sur un seul marché.

Le panel Dukascopy change trois choses : (1) **univers multi-actifs** (~45-55 instruments
après filtre de coût : FX, indices, métaux, commodités, obligations) → diversification réelle
et facteur commun moins écrasant ; (2) **coûts 5-20× plus faibles** (spreads FX 0,6-4 bps,
indices 1-8 bps) → le brut survit mieux au net ; (3) **15,7 ans de DEV** (2003-2018) avec
2008 (crise, trend fort), 2011-2013 (traversée du désert), 2014 (pétrole/dollar) et 2015
(SNB) → un test de robustesse de régime crédible. Les risques identifiés sont : la période
2011-2013 (peut tuer 2 des 3 sous-périodes), les corrélations en stress, la qualité des
données Dukascopy (prints corrompus détectés sur USDZAR/USDDKK/USDHKD/USDMXN/ITA → filtre
de validité des barres + écran de qualité pré-enregistrés), et le verrou DSR (n_trials ≥ 115).

## 4. Hypothèses pré-enregistrées du deep-dive (résumé ; détail dans PREREGISTRATION.md)

- **H1 (baseline)** : TSMOM 12 mois (signe du rendement 252 j), inverse-vol, vol cible 10 %,
  bande de non-trading, coûts spread+slippage → Sharpe net ≥ 0,8 sur DEV.
- **H2 (multi-horizon)** : combiner les signes 5/21/63/126/252 j réduit le turnover et le
  bruit → Sharpe ≥ baseline et meilleur DSR.
- **H3 (vol targeting)** : le scaling par vol réalisée (EWMA 63 j) et la covariance EWMA
  améliorent maxDD (< 0,25) sans casser le Sharpe ; ablation sans vol targeting attendue
  plus volatile, Sharpe net proche (les coûts changent).
- **H4 (risque)** : plafond par instrument (8 %), cap brut (3×) et bande de non-trading
  (0,5/N) → turnover ≤ 0,15/j, Sharpe ×2 ≥ 0,8.
- **H5 (variantes)** : z-score continu, stop-loss 21 j, dollar-neutre transverse, hebdo,
  cible 8 % → ≥ 3 variantes avec dispersion rapportée.
- **H6 (sélection)** : nested walk-forward train 756 / test 252 / embargo 5 (grille
  score × bande × fréquence) dans DEV uniquement ; jamais de choix sur le test.
