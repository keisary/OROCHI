# A2 — Le Porteur : littérature et diagnostic v0

## 1. L'effet : le carry de funding des perps

Sur un perpetual USDT-M, le funding est un transfert périodique (3 fixings/jour sur Binance) entre
longs et shorts qui ancre le prix du perp au spot. Quand le perp cote au-dessus du spot (funding > 0),
les longs paient les shorts : le funding est le **rendement de portage** (carry) de la position short
de perp, l'équivalent crypto du *carry* FX/commodities. La version delta-neutre (long spot + short perp)
encaisse le funding sans exposition directionnelle ; la version **cross-sectionnelle** (long les perps
à funding bas / short les perps à funding élevé, dollar-neutre, sans hedge spot) parie sur la
**dispersion** du funding et sur la correction des positionnements surchargés.

Références principales :

1. **Koijen, Moskowitz, Pedersen, Vrugt (2018), "Carry", JFE 127(2):197-225** — cadre unifié du
   carry (rendement attendu si les prix ne bougent pas) ; le carry prédit les rendements dans toutes
   les classes ; les stratégies de carry **co-crashent** et ont une skew négative ; la diversification
   et le vol-scaling sont les remèdes documentés.
2. **Brunnermeier, Nagel, Pedersen (2008), "Carry Trades and Currency Crashes", NBER WP 14473** —
   crash risk des carry trades : pertes brutales quand le facteur de risque se retourne ; skew négative.
3. **Menkhoff, Sarno, Schmeling, Schrimpf (2012), "Carry Trades and Global FX Volatility", JF 67(2)** —
   le carry est rémunéré pour l'exposition à la volatilité globale ; le vol targeting améliore le
   ratio rendement/risque.
4. **Schmeling, Schrimpf, Todorov (2023), "Crypto Carry", BIS WP 1087 (publié Management Science)** —
   le carry crypto (basis futures) atteint 60 %/an, est très persistant, **right-skewed**, prédit les
   crashes de prix et les liquidations ; la stratégie cash-and-carry a un Sharpe ~0,6 avant coûts,
   avec des drawdowns sévères sur la jambe futures (skew négative, ~25 %/mois de vol).
5. **Makarov & Schoar (2020), "Trading and Arbitrage in Cryptocurrency Markets", JFE 135(2):293-319** —
   frictions d'arbitrage et segmentation entre venues ; le basis/funding n'est pas librement
   arbitrable (capital, marges, juridique).
6. **He, Manela, Ross, von Wachter (2022), "Fundamentals of Perpetual Futures"** — pricing du perp,
   bornes de non-arbitrage, demande de levier ; le funding rémunère la demande de levier long.
7. **Liu, Tsyvinski, Wu (2022), "Common Risk Factors in Cryptocurrency", JF 77(2):1133-1177** —
   structure factorielle crypto (marché, taille, momentum) : le carry n'est pas neutre au momentum.
8. **Alexander, Choi, Park, Sohn (2020), "BitMEX bitcoin derivatives...", J. Futures Markets 40(1)** —
   mécanique du funding et découverte de prix sur les perps.
9. **Moreira & Muir (2017), "Volatility-Managed Portfolios", JF 72(4) ; Barroso & Santa-Clara (2015),
   "Momentum has its moments", JFE 116(1)** — le vol targeting améliore Sharpe/DD quand la vol est
   prévisible et que les rendements ne croissent pas proportionnellement à la vol.
10. **Harvey, Liu, Zhu (2016), RFS 29(1) ; Bailey & López de Prado (2014), "The Deflated Sharpe
    Ratio", JPM 40(5)** — multiple testing : un t de 2 ne suffit pas après N essais ; le DSR pénalise
    le max de N Sharpes sous H0.
11. **Littérature grise 2026 (à prendre avec prudence)** : Vine, "Crypto Carry: The Funding-Rate
    Cross-Section, Net of Costs and the Liquidation Tail" (cross-section OOS Sharpe 0,39, PBO 0,81,
    DD −35 % ; « le carry de niveau est mort, la cross-section est vivante mais mince ») ;
    AlphaForge, "Crypto Perpetual Carry" (Sharpe walk-forward 0,68, DD 19,6 %, échoue le DSR) ;
    "Risk Control as the Durable Edge" (SSRN, sleeve carry net ~1,0, perd 3 années sur 6, bootstrap
    95 % [0,11 ; 1,89] : le coupon funding n'est que 6–15 %/an, le price spread fait le reste).

### Où l'effet existe, quand il échoue, hyperparamètres typiques

- **Existe** : sur les perps liquides à funding persistant ; le carry cross-sectionnel est un facteur
  de risque/prime de crowding, positif en moyenne, surtout quand la dispersion du funding est élevée
  (bull alt, listings, mania de levier).
- **Échoue** : (a) **squeezes** — les shorts des noms à funding extrême sont les plus mangés par les
  rallyes paraboliques (skew négative, crashes en quelques jours) ; (b) **retournement de régime** de
  funding (2022, 2025) ; (c) **coûts** (turnover quotidien × 6 bps) ; (d) **nouveaux listings** à
  float faible : funding ±5–30 %/jour et prix qui triple en 2 jours — ce n'est pas du carry, c'est
  du squeeze ; (e) multiple testing : la meilleure case d'une grille est souvent un pic isolé.
- **Hyperparamètres typiques** (littérature + pratique) : lissage 3–30 j du funding ; rebalance
  quotidienne à hebdomadaire ; quantiles/terciles extrêmes (10–30 %) équipondérés ou en −z/vol ;
  dollar-neutre (Σw=0), gross 1 ; vol targeting 10–30 % annualisé ; filtre d'âge/historique
  (≥ 90 j) ou de liquidité ; exclusion/winsorisation des funding extrêmes (> 0,1–0,3 %/fixing) ;
  arrêt/dé-risquage en régime de squeeze.

## 2. Diagnostic de la v0 (A2-E08, meilleure variante, 14 essais)

Chiffres OOS dev (2086 j, 2020-09-14 → 2026-05-31, net 5+1 bps + funding) :

| convention | Sharpe | t | DSR(14) | maxDD | Sh×2 | turnover |
|---|---|---|---|---|---|---|
| moteur `w_t·f_t` (v0) | 1,068 | 2,55 | 0,788 | 0,520 | 0,860 | 0,272 |
| **réaliste `w_t·f_{t+1}`** | **0,933** | **2,23** | **0,686** | **0,537** | **0,726** | 0,272 |

- **Convention de funding = biais du backtest.** Le moteur facture `w_t·f_t` alors que la position
  ouverte à la clôture de t encaisse paie en réalité `f_{t+1}` (fixings de t+1). Le signal E08
  utilise `f ≤ t−1`, mais le funding est très autocorrélé (lag-1 médian 0,596 brut, 0,963 sur le
  lissage 7 j) : le backtest « choisit » en partie le funding qu'il va encaisser. Le corriger coûte
  0,14 de Sharpe et 0,10 de DSR. **Tout le deep-dive est réévalué en `f_{t+1}`** (la convention
  moteur reste reportée en second).
- **Décomposition réaliste (annualisée)** : prix +5,5 %, frais −5,9 %, **funding +27,2 %**, net
  +26,8 %, vol 28,7 %. Le P&L est un coupon de funding (positif chaque année : 30, 21, 17, 19, 12,
  35, 102 %/an) plus un price P&L très volatil (+77 % en 2021, −59 % en 2025).
- **Régimes** : Sharpe 2020 1,79 ; 2021 3,03 ; 2022 −0,20 ; 2023 1,70 ; 2024 0,39 ; 2025 **−0,81** ;
  2026 2,07 (151 j). Le carry ne paie pas en marché baissier/range (2025) mais le funding reste
  positif ; la casse vient du prix.
- **Drawdowns** : −53,7 % (2025-02-06 → 2025-09-09), −37,4 % (2023-10 → 2024-05), −22,9 %
  (2021-07 → 2022-11). Skew −0,46, kurtosis 14,3 (queues très épaisses).
- **Les crashes sont des squeezes de noms jeunes** : 2025-09-07 −18,1 % (MYXUSDT short 5 %,
  **+298 %** en un jour, listing de 80 j ; marché +10 %) ; 2025-09-06 −9,1 % (MYX +167 %) ;
  2024-02-29 −5,7 % (WIF +49 %, listing 42 j ; PEPE +46 %) ; 2025-02-07 −5,7 % (SWARMS +39 %,
  FARTCOIN +29 %). Les noms d'âge ≤ 90 j = **9,1 % des observations éligibles** mais **−11,3 % du
  P&L total** et l'essentiel des pires journées ; les buckets 90-120 j et 120-180 j sont positifs
  (+16 %, +18 %). Le filtre d'âge ≥ 90 j est donc le levier n°1 attendu.
- **Beta marché ≈ 0** (−0,036 vs equal-weight, −0,038 vs BTC) : le risque n'est pas un beta linéaire
  mais une skew de squeeze ; le carry est short-momentum (les noms à funding haut sont ceux qui
  montent) — la résidualisation momentum testée en v0 (E06) avait tué le signal, mais avec un
  schéma de pondération −z déjà faible (0,19) : à retester en quantile.
- **Le verrou DSR est arithmétique** : avec T=2086 et la skew/kurt de E08, DSR ≥ 0,95 exige un
  Sharpe annualisé d'environ **1,43 (n=14), 1,56 (n=27), 1,60 (n=35), 1,63 (n=40)** (SR0 du max de N
  essais sous H0 ≈ 0,73–0,92). Autrement dit : il faut gagner ~0,6 de Sharpe en plus de E08, pas
  0,1. Le vol targeting seul ne change pas le Sharpe ; il faut couper les queues (âge + squeeze +
  vol targeting) et/ou améliorer le signal (fraîcheur).
- **Coûts** : turnover 0,272/j = 5,9 %/an de frais, soit ~22 % du net. Un no-trade band / rebalance
  plus lente doit rendre 2–3 %/an.
- **Données** : funding quotidien = somme des 3 fixings (floored au jour) ; à la clôture de t, `f_t`
  est connu (dernier fixing 16:00 UTC) → en facturation réaliste `f_{t+1}`, **lag 0 est causal** et
  rafraîchit le signal de 24 h. Anomalies : funding jusqu'à +1,63 %/j (2021) et −30,4 %/j (COAI
  2025-10-24, nouveau listing) ; 0,36 % des obs éligibles |f| > 0,3 %/j.

## 3. Hypothèses du deep-dive

- **H2 (convention)** : en `f_{t+1}`, le signal doit être plus frais (`lag 0`) ; E08 perd ~0,13 de
  Sharpe mais reste > 0,8.
- **H3 (squeezes)** : exclure les listings < 90 j et/ou les candidats en run-up extrême (|r7| > 50 %)
  coupe la queue de squeeze et remonte Sharpe/DD sans casser le coupon de funding.
- **H4 (risque)** : vol targeting causal (cible 15–20 %, levier max 2) + bande de no-trade +
  éventuel cap de concentration ⇒ maxDD < 0,25 et turnover ≤ 0,2/j.
- **H5 (signal)** : fenêtre 3–14 j, quantile 20–30 %, pondération inverse-vol intra-jambe,
  résidualisation momentum en quantile, filtre de funding extrême asymétrique (à tester, la v0 a
  montré que l'exclusion symétrique |f| > 0,3 %/j détruit l'edge : E11 −0,02).
- **H6 (sélection)** : nested walk-forward (grille choisie dans la fenêtre train, jamais sur le
  test) + ≥ 3 variantes/seeds pré-enregistrées + ablations composant par composant.
