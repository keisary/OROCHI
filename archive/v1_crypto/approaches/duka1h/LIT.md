# DUKA1H — Littérature : overnight drift, intraday momentum, session effects, TSMOM intraday

Chantier : Dukascopy intraday 1h, 93 instruments, **DEV 2015-01-01 → 2020-12-31**,
hold-out 2021-01-01 → 2026-12-18 jamais lu. Ce document précède toute évaluation
nette : il fixe ce que la littérature prédit, ce qu'elle dit des coûts et des cas
d'échec, puis ce que nos données (barres 1h, bid seul) permettent de tester.

## 1. Overnight drift des actions / indices

- **Cliff, Cooper & Gulen (2008), « Return Differences between Trading and
  Non-Trading Hours: Like Night and Day », SSRN 1004081.** Sur les actions US et
  les indices (S&P 500, 1993-2006), le rendement *close → open* (overnight) est
  nettement supérieur au rendement *open → close* (intraday) : la quasi-totalité
  de la prime actions est gagnée hors séance. L'effet est large (toutes les
  actions, pas seulement les petites), persiste par sous-périodes, et n'est pas
  expliqué par le risque de gap. Les auteurs soulignent déjà que le capturer
  suppose de trader deux fois par jour et donc de payer le spread deux fois.
- **Lou, Polk & Skouras (2019), « A Tug of War: Overnight versus Intraday Expected
  Returns », Journal of Financial Economics 134(1), 192-213.** Décompose le
  rendement attendu en composantes overnight et intraday. La prime overnight est
  liée au risque systématique (bêta) et à l'attention des clientèles ; les
  rendements overnight et intraday sont négativement liés en coupe (les titres à
  fort bêta gagnent la nuit et perdent le jour). Conséquence testable sur indice :
  l'overnight porte la prime, l'intraday est plat ou négatif, et les deux
  composantes ne se compensent pas.
- **Admati & Pfleiderer (1988), « A Theory of Intraday Patterns: Volume and Price
  Variability », Review of Financial Studies 1(1), 3-40.** Fondement théorique
  des effets de séance : les traders liquides se concentrent à l'ouverture et à
  la clôture, d'où une volatilité et un volume en U ; la nuit, l'information
  s'accumule et se résorbe au gap d'ouverture.

**Quand l'effet échoue / coûts.** La littérature est explicite : l'overnight drift
est un phénomène de *friction* (gap risk, spreads élargis à la clôture et à
l'ouverture, shorts difficiles). Un aller-retour quotidien coûte 2 × (demi-spread
+ slippage) par jour, soit ≈ 7-10 %/an pour un indice à 2-3 bps de spread — du
même ordre que la prime overnight affichée (≈ 6-12 %/an). Les variantes
conditionnelles (après une séance intraday négative, filtre de tendance) réduisent
le nombre de nuits tradées mais pas le coût par nuit.

## 2. Intraday momentum (Gao et al.)

- **Gao, Han, Li & Zhou (2018), « Market Intraday Momentum », Journal of Financial
  Economics 129(3), 394-414.** Sur le S&P 500 (SPY, 1993-2013), le rendement de la
  **première demi-heure** (9:30-10:00 ET) prédit positivement celui de la
  **dernière demi-heure** (15:30-16:00 ET) ; R² hors échantillon de l'ordre de
  1-2 %, pouvoir prédictif renforcé les jours de forte volatilité/volume. Une
  stratégie long/short sur la dernière demi-heure fondée sur ce signal affiche des
  gains économiques significatifs avant coûts. Le papier documente aussi que le
  rendement overnight et la dernière demi-heure de la veille entrent dans la
  prévision.
- **Heston, Korajczyk & Sadka (2010), « Intraday Patterns in the Cross-section of
  Stock Returns », Journal of Finance 65(4), 1369-1407.** Effet opposé et
  complémentaire : périodicité intraday — le rendement d'un intervalle
  semi-horaire donné est corrélé positivement au même intervalle du jour
  précédent (persistance, pas momentum intra-jour). Rappelle que les patterns
  horaires sont fragiles et dépendent de la microstructure.

**Quand l'effet échoue / coûts.** Gao et al. travaillent en demi-heures ; en
barres 1h le premier et le dernier « demi-heure » sont mélangés à du pré-marché
(notre barre 09:00-10:00 ET contient 30 min de pré-ouverture). Le turnover d'une
position d'une heure est de 2/jour ; le coût de 2 jambes/jour (3-4 bps pour un
indice US) exige un signal bien plus fort que ce que la littérature rapporte
(rendement moyen de la dernière demi-heure × probabilité de signal correct).

## 3. TSMOM et reversal court terme

- **Moskowitz, Ooi & Pedersen (2012), « Time Series Momentum », Journal of
  Financial Economics 104(2), 228-250.** Le trend time-series existe sur 1-12 mois
  (lookbacks 1, 3, 6, 12 mois) sur 58 marchés ; les horizons courts (jours/semaines)
  sont dominés par le bruit et le coût. Positionnement volatilité-scalé, faible
  turnover mensuel.
- **Hurst, Ooi & Pedersen (2017), « A Century of Evidence on Trend-Following
  Investing », Journal of Portfolio Management 44(1), 15-29.** Le trend multi-actifs
  fonctionne sur 1880-2016 avec des lookbacks longs ; l'échec récent est lié à la
  baisse de volatilité et aux coûts, pas à la disparition de la prime.
- **Nagel (2012), « Evaporating Liquidity », Review of Financial Studies 25(7),
  2005-2039.** Reversal de court terme (1 jour) sur actions : la prime de
  liquidité est forte quand la volatilité est élevée, faible sinon ; un signal de
  reversal quotidien a un turnover élevé et survit mal aux coûts.
- **Ranaldo (2009), « Segmentation and time-of-day patterns in foreign exchange
  markets », Journal of Banking & Finance 33(12), 2199-2206.** Les rendements FX
  ont des patterns horaires liés aux sessions (Asie/Londres/NY) : la segmentation
  des marchés crée des fenêtres où l'information se transmet (ouverture de
  Londres, NY). Même logique que les effets de séance actions, mais en FX.

**Quand l'effet échoue / coûts.** En FX 1h, le spread médian (0,4-2 bps pour les
majeurs, 5-20 bps pour les exotiques) et 2 jambes/jour rendent toute règle à
turnover quotidien très sensible aux coûts ; les horizons mensuels (MOP) ne
produisent plus d'alpha depuis 2015 sur ce panel (chantier DUKA daily, 2003-2018 :
NO-GO, trend FX ≈ 0).

## 4. Cross-section intraday

- **Lustig, Roussanov & Verdelhan (2011), « Common Risk Factors in Currency
  Markets », Review of Financial Studies 24(11), 3731-3777.** Facteurs communs en
  FX (dollar, carry, momentum) : la force relative entre devises est un facteur
  documenté, sur des horizons mensuels.
- **Lou, Polk & Skouras (2019)** (cf. supra) : la coupe overnight/intraday est
  systématique et liée au risque ; elle suggère une force relative *intra-séance*
  (indices d'une même région) plus qu'une coupe FX.

**Quand l'effet échoue / coûts.** Un portefeuille cross-sectionnel rebalancé
chaque jour a un turnover de 1-2/jour ; en hebdomadaire il tombe à 0,2-0,4/jour
mais le signal perd sa composante horaire. Peu de littérature intraday FX
robuste ; c'est le maillon faible de ce chantier.

## 5. Diagnostic pour OROCHI (v0 / DUKA daily) et nos données

- Le chantier **DUKA daily (2003-2018) est NO-GO** : trend multi-horizons FX ≈ 0
  brut, coûts = tout le reste ; les horizons 5-21 j sont un reversal négatif.
  Ce chantier-ci teste une **autre classe d'hypothèses** (overnight / session /
  momentum intra-jour), invisibles en daily.
- **Ce que nos barres 1h permettent** (audit DEV, 79 instruments présents en
  2015-2020, 78 avec spread 1d DEV, 42 549 heures, 2,37 M barres) :
  - Sessions : indices US en ET (9:00-16:00), Europe en heure locale (9:00-17:00),
    Japon/HK/Australie idem ; FX 24h ; les indices Dukascopy ne cotent que
    ~15 h/jour jusqu'en 2018 puis ~23 h/jour en 2019-2020 (changement de plage de
    cotation à documenter).
  - Décomposition **brute** overnight/intraday sur indices (fenêtre de séance
    locale, DEV, séances complètes) : overnight annualisé positif et souvent >
    intraday — USA500 +6,1 %/an (Sharpe 0,48) vs intraday +5,6 % (0,43) ; USATECH
    +12,0 (0,88) vs +8,8 (0,55) ; DEU +11,8 (0,90) vs −4,4 (−0,28) ; ESP +12,1
    (0,90) vs −13,9 (−0,88) ; USSC2000 (2019-2020) +14,4 (0,69) vs −3,4 (−0,16) ;
    intraday négatif sur 8 des 14 indices.
    Le spread médian DEV des indices est de 1,5-7,6 bps → 2 jambes/jour coûtent
    ≈ 6-22 %/an : la prime overnight brute est **presque entièrement absorbée**.
  - **Gao et al. en 1h** : corrélation premier-heure (09:00-10:00 ET) → dernière
    heure (15:00-16:00 ET) ≈ −0,09 (USA500), −0,06 (USATECH), 0,00 (DEU) — pas
    de momentum intraday détectable à cette résolution.
  - **TSMOM horaire** : corr(past k h, next 1 h) ≈ |0,01| pour k = 1-240 h sur
    EURUSD/USDJPY ; l'autocorrélation 24 h est nulle (EURUSD 0,011).
  - **Overnight** : autocorrélation négative (−0,10 à −0,17) et corr(intraday t,
    overnight t+1) ≈ −0,15 sur USA500 → un signal *reversal* conditionnel
    (acheter la nuit après une séance intraday baissière) est le seul candidat
    overnight à moitié moins de nuits ; le gain brut conditionnel (≈ 3,9 bps/nuit
    tradée) reste sous le coût d'un aller-retour (3,3 bps pour USA500).
  - **Week-end** : le gap vendredi-close → dimanche-open est négatif sur les
    majeurs FX (−2 à −6 bps, t ≈ −2 à −3,7) mais coûte 2-4 bps → marginal ;
    positif sur crypto mais spreads 20-227 bps → intraitable.

## 6. Hypothèses pré-enregistrées (détail dans `PREREGISTRATION.md`)

1. **H1 overnight drift** : long indices pendant la nuit (close 16:00 ET → open
   09:00 ET), flat intraday ; variantes : panier US vs tous indices, exposition
   1,0 / 0,5, long overnight + short intraday, conditionnel (intraday veille < 0),
   filtre tendance 200 j, vol targeting 10 %, sélection nested walk-forward.
2. **H2 intraday momentum / sessions** : Gao 1h (première heure → dernière heure)
   long/short et long-only sur panier US ; momentum d'ouverture Londres et NY sur
   les majeurs FX.
3. **H3 TSMOM intraday** : signe du rendement passé 24 h et 120 h sur FX, 120 h
   sur indices, reversal 24 h FX.
4. **H4 cross-section** : momentum cross-sectionnel indices (5 j, top/bottom 3,
   hebdo) et FX (21 j, top/bottom 10, hebdo).
5. **H5 autres** : short gap week-end FX majeurs ; overnight long XAUUSD.

Verdict attendu au vu de la littérature et de l'arithmétique des coûts : aucun
candidat ne devrait franchir les 6 seuils (Sharpe net ≥ 0,8, t ≥ 2, DSR ≥ 0,95
avec n_trials ≈ 162, maxDD < 0,25, ×2 ≥ 0,8, turnover ≤ 1,0/j) ; l'objet du
chantier est de le mesurer proprement, de quantifier la prime overnight brute et
son point mort de coût, et de livrer les briques réutilisables pour le composite
(décomposition overnight/intraday, reversal conditionnel, gaps de week-end).
