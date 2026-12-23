# A4 « Le Filtre » — Littérature (méta-labeling, triple-barrière, sizing, calibration)

**Conclusion clé** : la littérature ne promet pas de Sharpe additif par le méta-labeling — elle
promet *précision et contrôle du risque* (moins de faux signaux, sizing borné, DD plus bas) à
condition de (i) calibrer les probabilités, (ii) plafonner la concentration, (iii) ne pas
transformer un filtre en pari mono-titre, et (iv) tenir le turnover. Notre échec v0 (DD 0.725,
×2 0.781) est exactement le mode d'échec décrit ; le remède est le risk overlay, pas le modèle.

## 1. Méta-labeling et triple-barrière (la méthode)

- **López de Prado, M. (2018), *Advances in Financial Machine Learning*, Wiley — ch. 3
  « Labeling » (§3.4 triple-barrier, §3.5-3.7 meta-labeling)**. Le triple-barrière pose deux
  barrières horizontales (± k·σ, σ = vol réalisée × √H) et une barrière verticale (H barres) ;
  le label est la première barrière touchée. Le **méta-labeling** garde le *côté* du signal
  primaire (règle discrétionnaire : ici `tsmom_30`) et entraîne un classifieur binaire à
  prédire si ce signal va *réussir* (barrière favorable d'abord). Sortie : p ∈ [0,1] → taille
  de la position, 0 = pas de trade. Bénéfices annoncés : meilleure précision (précision/rappel
  de la classe 1), réduction des faux positifs, séparation « côté » / « taille » qui limite le
  sur-ajustement du modèle primaire. Limite explicite : le méta-modèle n'ajoute **aucun signal
  de direction** ; il ne peut que *filtrer* et *dimensionner* — si le primaire n'a pas d'edge,
  le filtre n'en crée pas.
- **López de Prado (2018), ch. 4 « Sample Weights » et ch. 7 « Cross-Validation in Finance »**.
  Labels chevauchants (H=14, signal quotidien) ⇒ observations non indépendantes :
  pondération par *uniqueness* (1/concurrence) et **purged K-fold avec embargo** ; sans purge,
  le classifieur voit dans le train des labels dont la fenêtre recouvre le test (fuite
  mécanique). C'est la raison du protocole train 365 / test 90 / embargo 7 + purge `t+H < test`.
- **López de Prado (2018), ch. 10 « Bet Sizing »**. Taille ≠ (p − seuil) linéaire : la
  littérature propose (a) la **mise de Kelly** f = 2p − 1 (ou p − (1−p) pour un payoff
  symétrique), (b) des **tailles bornées** [0, 1] pour absorber l'incertitude du modèle,
  (c) la *meta-probabilité* issue de la calibration. Un sizing ∝ (p − seuil) sans borne,
  renormalisé à |w|=1, fait exploser la taille des rares titres au-dessus du seuil : c'est un
  des modes d'échec que le ch. 10 cherche à éviter.
- **López de Prado & Lewis (2019), « Detection of False Investment Strategies Using
  Unsupervised Learning Methods », *Quantitative Finance* 19(9)** — PBO/CSCV : un filtre qui
  améliore le Sharpe sur un seul essai n'est pas distinguable de la chance quand on a essayé
  plusieurs variantes ; d'où le DSR/PBO dans le juge (ici DSR sur n_trials cumulé).
- **Bailey, D. & López de Prado, M. (2014), « The Deflated Sharpe Ratio: Correcting for
  Selection Bias, Backtest Overfitting and Non-Normality », *Journal of Portfolio Management*
  40(5)**. Formule DSR = Φ((SR − SR0)·√(T−1) / √(1 − γ3·SR + (γ4−1)/4·SR²)), SR0 = E[max SR]
  sous n_trials. Conséquence pratique pour nous : chaque essai pré-enregistré en plus coûte
  cher (n_trials=2 → SR requis ≈ 0.91 ; n=5 → ≈ 1.19 ; n=10 → ≈ 1.35 ; n=20 → ≈ 1.49).
- **Guo, C., Pleiss, G., Sun, Y., Weinberger, K. (2017), « On Calibration of Modern Neural
  Networks », ICML** ; **Niculescu-Mizil & Caruana (2005), ICML**. Les scores de classifieurs
  à base d'arbres boosting sont **sur-confidents** (p=0.58 pour un vrai taux de 29 % dans
  notre diagnostic) : les seuils absolus dans l'espace p ne veulent rien dire sans calibration
  (isotone/Platt, ajustée dans le train). Le rang est bon (AUC 0.62), l'échelle non.

## 2. Trend following crypto et volatility targeting

- **Moskowitz, T., Ooi, Y., Pedersen, L. (2012), « Time Series Momentum », *Journal of
  Financial Economics* 104** ; **Hurst, Ooi, Pedersen (2017), « A Century of Evidence on
  Trend-Following Investing », *JPM* 44(1)** : le TSMOM est l'effet le plus robuste de la
  littérature ; Sharpe publiés 0.5–1.0 brut selon actifs/période, **DD 20–50 %** et
  **turnover** sensible aux coûts. En crypto, **Liu & Tsyvinski (2021), « Risks and Returns
  of Cryptocurrency », *Review of Financial Studies* 34(6)** et **Liu, Tsyvinski, Wu (2022),
  « Common Risk Factors in Cryptocurrency », *Journal of Finance* 77(2)** trouvent momentum et
  marché comme facteurs dominants ; les Sharpe annoncés sont élevés (0.8–1.5) mais sur des
  portefeuilles **largement diversifiés** (market-cap/volume-weighted, des dizaines d'actifs),
  pas sur 3–5 noms.
- **Moreira, A. & Muir, T. (2017), « Volatility-Managed Portfolios », *Journal of Finance*
  72(4)** : scaler l'exposition par l'inverse de la vol réalisée améliore le Sharpe (surtout
  actions/crédit où la vol prédit les rendements) et **réduit fortement les drawdowns** ; gain
  typique 10–20 % de Sharpe, pas plus.
- **Harvey, C., Hoyle, E., Korgaonkar, R., Rattray, S., Sargaison, M., Van Hemert, O. (2018),
  « The Impact of Volatility Targeting », *JPM* 45(1)** : sur 60+ actifs, le vol targeting
  réduit la vol et les extrêmes ; le gain de Sharpe est réel pour les actions (effet de levier
  négatif prix/vol), **quasi nul pour les obligations/commodities** ; en crypto, les études
  récentes (vol-managed BTC/ETH, 2016-2026) trouvent un **gain de DD net, pas de Sharpe**.
  ⇒ en crypto, attendre du vol-targeting **surtout du DD**, pas du Sharpe.
- **Coûts** : tous les travaux TSMOM insistent sur le turnover (rebalancing quotidien =
  destruction de Sharpe net). Le chiffre v0 (turnover 0.60/j, ×2 coûts → −0.22 de Sharpe)
  est cohérent avec la littérature : **réduire la fréquence de rebalance** est le levier
  coûts, pas l'optimisation du modèle.

## 3. Diagnostic de l'échec v0 au regard de la littérature

| Symptôme v0 (E01) | Chiffre | Lecture littérature |
|---|---|---|
| Book concentré | 4.85 noms/j investi ; **32 % des jours investis = 1 seul nom** ; max\|w\| moyen 0.62 ; HHI 0.56 | Le méta-labeling est un **filtre**, pas un pari mono-titre. Un book 1–5 noms a une vol idiosyncratique énorme ; ni Liu-Tsyvinski ni López de Prado ch.10 ne recommandent cela. |
| maxDD | **0.725** (pic 2021-11-30 → creux 2022-04-18, récupéré 2023-12-22 ; 2e DD 0.495 jamais récupéré) | La littérature attend 20–50 % ; 0.725 = concentration + absence de vol targeting. **Le vol targeting est le remède n°1**. |
| Turnover / coûts | 0.598/j ; entrées ≈ sorties ≈ 1.03 nom/jour pour 4.85 noms tenus ; ×2 → Sharpe 0.781 | Churn de seuil : la sélection binaire p>0.55 bascule chaque jour. Rebalance plus lente (H=14) + hystérésis + no-trade band = levier ×2. |
| Probabilités non calibrées | p moyen 0.65 sélectionné → win 29 % ; AUC 0.623 ; décile 9 : p 0.58 → 28 % | Guo et al. (2017) : boosting sur-confiant. **Seuil absolu 0.55 = quantile arbitraire** ; la calibration (isotone) et/ou un seuil en quantile cross-sectionnel sont nécessaires. |
| Signal primaire | `tsmom_30` Sharpe 0.741, mais **0.06 sur 2024-06→2026-05** | La mort récente du momentum crypto (post-2024) est le vrai plafond : le filtre ne peut pas créer d'edge quand le primaire est plat. Sous-période 3 : cible de survie = rester ≥ 0 (critère : positif dans ≥ 2/3). |

## 4. Ce que la littérature suggère de changer (et que nous testerons)

1. **Book diversifié** : ne pas normaliser |w|=1 sur 3 noms ; plafonner |w_i| (≤ 0.10), exiger
   un nombre minimum de noms ou scaler l'exposition par la vol du book.
2. **Vol targeting** (cible 30–40 % annualisée) sur la vol réalisée du portefeuille
   (60 j, causale) + **cap de drawdown** (CPPI-like : réduire l'exposition quand le DD courant
   dépasse un seuil). Attendu : maxDD < 0.25, Sharpe stable.
3. **Sizing borné et calibré** : p calibrée dans le train (isotone), taille
   f = clip(2p_cal − 1, 0, 1) ou (p_cal − c)_+ borné ; ou seuil en quantile cross-sectionnel.
4. **Rebalance plus lente** (7 ou 14 jours, H=14 = horizon du label) + hystérésis : turnover
   cible < 0.25/j.
5. **Tuning imbriqué** (hyperparamètres LightGBM + seuil) DANS le train, 3 seeds, ablations.
6. **Label** : H=14, k=1.5 (brief) ; tester k ∈ {1.0, 2.0} et H ∈ {7, 21} en ablation
   (base rate 18.9 %, stable 15–23 % par année).

## Références (complètes)

- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. ch. 3, 4, 7, 10.
- López de Prado, M. & Lewis, M. (2019). Detection of false investment strategies using
  unsupervised learning methods. *Quantitative Finance*, 19(9), 1555–1565.
- Bailey, D. & López de Prado, M. (2014). The deflated Sharpe ratio. *J. Portfolio
  Management*, 40(5), 94–107.
- Bailey, D., Borwein, J., López de Prado, M., Zhu, Q. (2017). The probability of backtest
  overfitting. *J. Computational Finance*, 20(4), 39–69.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. (2017). On calibration of modern neural
  networks. *ICML*.
- Moskowitz, T., Ooi, Y., Pedersen, L. (2012). Time series momentum. *J. Financial
  Economics*, 104(2), 228–250.
- Hurst, B., Ooi, Y., Pedersen, L. (2017). A century of evidence on trend-following
  investing. *J. Portfolio Management*, 44(1), 15–29.
- Liu, Y. & Tsyvinski, A. (2021). Risks and returns of cryptocurrency. *Review of Financial
  Studies*, 34(6), 2689–2727. Liu, Y., Tsyvinski, A., Wu, X. (2022). Common risk factors in
  cryptocurrency. *Journal of Finance*, 77(2), 1133–1177.
- Moreira, A. & Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4),
  1611–1644.
- Harvey, C. et al. (2018). The impact of volatility targeting. *J. Portfolio Management*,
  45(1), 14–33.
- Kelly, J. (1956). A new interpretation of information rate. *Bell System Tech. J.*
- MacLean, L., Thorp, E., Ziemba, W. (2011). *The Kelly Capital Growth Investment Criterion*.
