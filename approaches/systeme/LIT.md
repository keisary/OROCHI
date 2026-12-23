# Système composite — Littérature (LIT.md)

Chantier « Système composite » : détecteur de régime causal + gating/MoE d'experts
(momentum, carry, reversal, méta-filtre) + overlay de risque. Ce document fixe ce que dit
la littérature **avant** toute évaluation, puis diagnostique les échecs v0.

## 1. Régimes de marché et modèles à changements de régime

- **Hamilton, J. D. (1989).** *A New Approach to the Economic Analysis of Nonstationary Time
  Series and the Business Cycle.* Econometrica 57(2), 357–384. — Modèle de Markov à
  changements de régime (MSM), filtre forward/backward, vraisemblance par filtre de
  Kalman/Hamilton. Le filtre (probabilités conditionnelles à l'information ≤ t) est causal ;
  le lisseur (Viterbi/smoothing) ne l'est pas et doit être proscrit en trading.
- **Ang, A. & Bekaert, G. (2002).** *International Asset Allocation with Regime Shifts.*
  Review of Financial Studies 15(4), 1137–1187. — Les régimes persistent (transitions
  diagonales ≈ 0.95–0.98/jour), et l'allocation conditionnelle aux régimes améliore le
  rendement/risque hors échantillon par rapport à une allocation statique, surtout via la
  prévision de volatilité.
- **Guidolin, M. & Timmermann, A. (2007).** *Asset Allocation under Multivariate Regime
  Switching.* Journal of Economic Dynamics and Control 31(11), 3503–3544. — 2 à 4 états
  suffisent ; les régimes se distinguent surtout par la volatilité et les corrélations, moins
  par les moyennes (bruit d'estimation). Trop d'états → sur-ajustement et instabilité du gating.
- **Kritzman, M., Page, S. & Turkington, D. (2012).** *Regime Shifts: Implications for Dynamic
  Strategies.* Financial Analysts Journal 68(3), 22–39. — Détection de régimes par
  « dynamic allocation » / turbulence ; améliore le drawdown, coûts de transaction et
  faux signaux à surveiller.
- **Nystrup, P., Madsen, H. & Lindström, E. (2018).** *Dynamic Portfolio Optimization across
  Hidden Market Regimes.* Quantitative Finance 18(1), 83–95 (voir aussi Nystrup, Madsen &
  Lindström 2017, *Long memory of financial time series and hidden Markov models with
  time-varying parameters*, J. Forecasting 36(8)). — HMM gaussien sur rendements/vol, estimé
  sur fenêtre glissante (ou online), utilisé pour des portefeuilles mean-variance
  conditionnels ; l'état HMM améliore le Sharpe et réduit les pertes extrêmes, mais la
  performance dépend fortement de la persistance estimée et de la stabilité des paramètres.
- **Ardia, D., Bluteau, K. & Rüede, M. (2019).** *Regime Changes in Bitcoin GARCH Volatility
  Dynamics.* Finance Research Letters 29, 266–271. — Evidence crypto : forte hétérogénéité
  de volatilité par régimes ; un modèle à 2 régimes (calme/stress) capture l'essentiel.

**Ce que ça implique pour nous** : HMM gaussien 2 états sur rendements de marché + log-vol,
ajusté sur le train seul (365 j par fold), **filtrage forward** pour rester causal ; variante
robuste par seuils (vol 30 j vs médiane 365 j, tendance 20 j) sans optimisation. Persistance
attendue élevée (~0.95) ; pas de Viterbi/smoothing.

## 2. Mixture of Experts (MoE) et gating

- **Jacobs, R. A., Jordan, M. I., Nowlan, S. J. & Hinton, G. E. (1991).** *Adaptive Mixtures
  of Local Experts.* Neural Computation 3(1), 79–87. — Un gating network pondère des experts
  spécialisés ; l'erreur d'ensemble entraîne le gating à router par sous-région de l'espace
  d'entrée.
- **Jordan, M. I. & Jacobs, R. A. (1994).** *Hierarchical Mixtures of Experts and the EM
  Algorithm.* Neural Computation 6(2), 181–214. — Hiérarchie régime → experts → poids ;
  EM pour les paramètres.
- **Shazeer, N. et al. (2017).** *Outrageously Large Neural Networks: The Sparsely-Gated
  Mixture-of-Experts Layer.* ICLR — en pratique le gating est bruité/instable et doit être
  régularisé (load balancing, sparsité) ; sans données massives, un gating simple et
  fortement régularisé (shrinkage) est préférable.
- **López de Prado, M. (2018).** *Advances in Financial Machine Learning.* Wiley — ch. 3
  (meta-labeling, triple-barrière), ch. 7 (purged CV + embargo) : le méta-modèle apprend
  *quand* un signal primaire a raison, pas le signe. A4 a montré un gain de précision
  (AUC 0.62, Sharpe 0.996) mais un turnover ×3 et un maxDD 0.725 → à utiliser comme expert
  borné par l'overlay.

**Ce que ça implique** : gating hiérarchique à 2 états de régime, poids d'experts estimés
**sur le train** (Sharpe net par état, positif seulement, normalisé), shrinkés vers
l'allocation pooled (λ≈0.3), états peu peuplés → repli sur pooled. Pas de réseau à
apprendre (données : ~365 j/fold, ~45 noms).

## 3. Vol targeting et contrôle du risque

- **Barroso, P. & Santa-Clara, P. (2015).** *Momentum has its Moments.* Journal of Financial
  Economics 116(1), 111–120. — Le momentum a une volatilité très variable et des crashes
  liés aux pics de vol ; le scaler à vol constante (cible ≈ 12–15 % actions) double le
  Sharpe et divise le maxDD par ~2. Mécanisme identique en crypto (momentum crash de 2022).
- **Moreira, A. & Muir, T. (2017).** *Volatility-Managed Portfolios.* Journal of Finance
  72(4), 1611–1644. — Vol targeting à partir de la vol réalisée passée (1 mois) : Sharpe
  amélioré, alpha sur les facteurs, surtout pour momentum et carry ; lien avec l'aversion
  au risque par régime de vol.
- **Harvey, C. R., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M. & van Hemert, O.
  (2018).** *The Impact of Volatility Targeting.* Journal of Portfolio Management 45(1),
  14–33. — Le vol target réduit les queue events et le maxDD (effet plus fort que sur le
  rendement) ; effets de levier/friction à surveiller ; cible raisonnable ≈ 0.8–1.0× la vol
  long terme du portefeuille.
- **Grossman, S. J. & Zhou, Z. (1993).** *Optimal Investment Strategies for Controlling
  Drawdowns.* Mathematical Finance 3(3), 241–276. — Contrôle optimal du drawdown : réduire
  l'exposition quand la perte depuis le pic atteint un seuil (CPPI/throttle), réallouer vers
  l'actif sans risque ; garantit un plancher théorique si les marchés sont continus.
- **Moskowitz, T. J., Ooi, Y. H. & Pedersen, L. H. (2012).** *Time Series Momentum.* JFE
  104(2), 228–250 ; **Daniel, K. & Moskowitz, T. J. (2016).** *Momentum Crashes.* JFE
  122(2), 221–247. — Momentum TSM robuste multi-actifs, mais crashes brutaux après les
  bear markets à forte vol (rebonds violents) → gating/vol scaling en régime stress.

## 4. Crypto : momentum, carry, reversal

- **Liu, Y., Tsyvinski, A. & Wu, X. (2022).** *Common Risk Factors in Cryptocurrency.*
  Journal of Finance 77(2), 1133–1177. — Facteurs crypto : market, size, momentum (1–4
  semaines) ; momentum robuste cross-sectionnel, mais faible capacité et coûts élevés.
- **Grobys, K. & Sapkota, N. (2019).** *Cryptocurrencies and Momentum.* Economics Letters
  180, 6–10. — Momentum crypto positif mais dépendant de l'échantillon/période.
- **Corbet, S., Lucey, B., Urquhart, A. & Yarovaya, L. (2019).** *Cryptocurrencies as a
  Financial Asset: A Systematic Analysis.* International Review of Financial Analysis 62,
  182–199. — Volatilité extrême, saisonnalité, dépendance au régime ; les coûts et la
  liquidité des alts sont des contraintes de premier ordre.
- **Carry/funding** : la littérature practitioner (basis/carry perps : funding rémunère les
  shorts quand il est positif) documente un carry élevé mais exposé aux squeezes et à la
  convention de facturation ; A2 a montré que le P&L de E08 vient à ~100 % du funding
  (fragile à la convention f_t vs f_{t+1} : DSR/DD). → carry à traiter comme expert
  secondaire, avec lag strict et plafond de poids par nom.
- **Reversal** : S0 `reversal_5` = −0.16 sur le panel (échec v0). La littérature crypto
  trouve surtout du reversal court terme **conditionnel à la liquidité/vol** ; en régime
  calme il est noyé par le momentum. → expert borné, activable par le gating seulement.

## 5. Diagnostic des échecs v0 au regard de la littérature

1. **maxDD 0.45–0.73 partout** : c'est exactement le motif « momentum crash / vol clustering »
   de Barroso–Santa-Clara et Daniel–Moskowitz. v0 n'avait **aucune couche de risque**
   (pas de vol target, pas de cap de drawdown, pas de plafond |w_i|) ; les signaux bruts
   étaient à gross 1 → vol réalisée 50–80 %/an et queues épaisses. Le vol target + throttle
   de drawdown est le levier n°1 attendu (réduction ≈ proportionnelle de la vol et du DD).
2. **Coûts ×2** : turnover 0.6–1.1/j (A1, A4) est le tueur n°2 identifié par Harvey et al.
   et par la littérature crypto (frictions). v0 ne contrôlait ni le turnover (rebalance,
   lissage, bande de no-trade) ni la concentration (A4 : 4.8 noms/j → 20 %/nom).
3. **Fragilité inter-essais / DSR** : A2 14 essais, A1 4 essais ; peu de structure
   économique, beaucoup de variantes voisines. Le passage à un système à **peu de
   paramètres** (régime, gating shrinké, overlay) et des ablations pré-enregistrées doit
   réduire le risque de sélection.
4. **Ce qui manque** : (a) un détecteur de régime causal (HMM 2 états ou seuils) pour router
   les experts ; (b) un méta-allocateur régularisé ; (c) un overlay de risque obligatoire ;
   (d) des ablations et ≥3 seeds ; (e) un méta-filtre A4 comme expert borné (turnover lissé,
   plafond |w_i|) plutôt qu'approche autonome.

**Hypothèse directrice (pré-enregistrée avant tout OOS)** : un composite dollar-neutre
(momentum + carry + méta-filtre, gating régime HMM/Seuils, allocation train-only) avec
overlay de risque (vol target ≈25 % ann., throttle de drawdown 8–16 %, plafond |w_i| ≤5 %,
lissage du turnover) peut ramener le maxDD sous 0.25 et tenir Sharpe ≥0.8 à coûts ×2, là
où les approches v0 échouaient sur ces deux portes. Le DSR (n_trials cumulé ≥ 47) reste le
verrou le plus probable : il exige un Sharpe net nettement supérieur à 1.2.
