# A6 « Le Joueur » — LIT.md (littérature RL profond pour le trading)

## Références

1. **Jiang, Xu & Liang (2017)**, *A Deep Reinforcement Learning Framework for the Financial
   Portfolio Management Problem*, arXiv:1706.10059. Architecture EIIE (un évaluateur par
   actif, mémoire de portefeuille), softmax sur poids, backtests crypto 30 min avec
   commission 0,25 % ; « ≥ 4× en 50 jours ». Critiques connues : tests de 50 jours seulement
   (3 ères de 50 j), période 2017 haussière, poids long-only, pas de walk-forward ni de
   correction de multiple testing.
2. **Liu, Yang, Chen, Zhang, Yang, Xiao & Wang (2020)**, *FinRL: A Deep Reinforcement
   Learning Library for Automated Stock Trading in Quantitative Finance*, arXiv:2011.09607,
   NeurIPS 2020 Deep RL Workshop. Bibliothèque (PPO, SAC, A2C, DDPG…), flux
   train/validation/test « rolling window », coûts de transaction et aversion au risque
   paramétrables ; insiste sur la reproductibilité et le fait que le réglage se fait sur
   validation, jamais sur test.
3. **Zhang, Zohren & Roberts (2020)**, *Deep Reinforcement Learning for Trading*,
   Journal of Financial Data Science 2(2):25–46, arXiv:1911.10107. 50 futurs liquides
   2011–2019 ; **volatility scaling** (positions normalisées par vol réalisée, cible de
   vol dans la récompense) ; battent le time-series momentum malgré des coûts élevés ;
   l'agent apprend à suivre les tendances sans retourner le book en consolidation.
4. **Moody & Saffell (2001)**, *Learning to Trade via Direct Reinforcement*, IEEE
   Transactions on Neural Networks 12(4):875–889. Optimisation directe de critères
   risque-rendement : **differential Sharpe ratio**, downside deviation ratio, avec coûts
   de transaction ; montre que maximiser un critère ajusté du risque est plus stable que
   maximiser le profit brut, et que la fréquence de trading baisse quand les coûts montent.
5. **Hambly, Xu & Yang (2023)**, *Recent Advances in Reinforcement Learning in Finance*,
   Mathematical Finance 33:437–503, arXiv:2112.04553. Enquête : l'essentiel des succès RL
   concerne l'exécution optimale et le market making (environnement quasi stationnaire) ;
   le portefeuille multi-actifs souffre de **non-stationnarité, faible rapport
   signal/bruit, efficacité d'échantillonnage** ; souligne le risque de sur-apprentissage
   et le besoin de validation hors échantillon rigoureuse.
6. **Millea (2021)**, *Deep Reinforcement Learning for Trading — A Critical Survey*,
   Data 6(11):119. Revue critique : peu d'études considèrent simultanément coût, slippage
   et spread ; fenêtres de test courtes ; surapprentissage ; propose hiérarchie
   holding/trading et risk parity (Millea & Edalat 2023, IJFS 11:10).
7. **Pigorsch & Schäfer (2021)**, *High-Dimensional Stock Portfolio Trading with Deep
   Reinforcement Learning*, arXiv:2112.04755. DQN sur 10 à 500 actions US, 48 portefeuilles,
   sensibilité explicite au niveau de coûts (1–500 bps) : les performances s'effondrent
   quand les coûts montent et que le portefeuille est concentré ; un seul jeu
   d'hyperparamètres pour tous les portefeuilles.
8. **Bailey & López de Prado (2014)**, *The Deflated Sharpe Ratio: Correcting for Selection
   Bias, Backtest Overfitting, and Non-Normality*, Journal of Portfolio Management
   40(5):94–107 ; **López de Prado (2018)**, *Advances in Financial Machine Learning*
   (walk-forward purgé, embargo, PBO). Le DSR pénalise le nombre d'essais : avec T ≈ 2085 j,
   le Sharpe annualisé exigé pour DSR ≥ 0,95 passe de ≈ 0,90 (n=2) à ≈ 1,30 (n=8) puis
   ≈ 1,43 (n=15).
9. **Zhang, Zohren & Roberts (2020)**, *Deep Learning for Portfolio Optimization*,
   arXiv:2005.13665 — objectif CVaR sur réseau profond ; la formulation du risque dans la
   perte (queue) change le drawdown plus que l'architecture.

## Ce que dit la littérature (synthèse)

- **L'effet existe mais il est fragile.** Les résultats RL publiés sur crypto (Jiang et al.)
  ou actions (Pigorsch & Schäfer) sont obtenus sur des fenêtres courtes ou des périodes
  favorables, souvent sans coûts réalistes, et sans correction de multiple testing. Dès
  qu'on applique un walk-forward purgé long (6 ans, 24 folds), les Sharpe publiés de 1–3
  retombent à 0,5–1,0 (cf. aussi nos v0 : A1 0,99, A2 1,07, A4 1,00).
- **Le tueur n°1 est le drawdown / le risque de queue**, pas le signal moyen. Les crypto
  alts sont très volatils et corrélés en crash ; sans normalisation de vol ni plafond de
  concentration, une politique `|w|₁ = 1` peut perdre 50–70 % en drawdown. Les remèdes
  établis : **volatility scaling / vol targeting** (Zhang et al. 2020), contraintes de
  concentration, pénalité de risque explicite (differential Sharpe, downside deviation,
  CVaR ; Moody & Saffell, Zhang et al. 2020b).
- **Le tueur n°2 est le turnover.** À 6 bps par unité de turnover, 0,6/jour coûte ≈ 13 %/an ;
  les articles qui stressent les coûts (Pigorsch & Schäfer ; Millea) montrent que l'edge
  disparaît souvent à ×2–×5. Les leviers : lissage des poids, bande de non-trading,
  rebalance moins fréquente, persistance dans la politique (α·w_prev), features à horizon
  plus long.
- **Hyperparamètres typiques** : petites MLP par actif (16–64 unités, tanh), PPO clip 0,2,
  γ 0,95–0,99, GAE λ 0,9–0,95, lr 1e-4–3e-3, 3–10 epochs, récompense = rendement net
  (log ou net de coûts) souvent normalisée par la vol ; entraînement par fenêtre glissante
  (1 an) avec ré-entraînement périodique ; **ensembles de seeds** (3–10) pour réduire la
  variance.
- **Évaluation** : walk-forward purgé avec embargo (López de Prado), DSR sur le nombre
  total d'essais, ≥ 3 seeds avec dispersion rapportée, ablations, nested tuning à
  l'intérieur du train. Toute évaluation sur le test sans pré-enregistrement est un essai
  caché.

## Diagnostic de l'échec v0 au regard de la littérature

v0 (A6-E01) : Sharpe OOS 0,798, t 1,91, DSR 0,918, maxDD 0,612, Sharpe ×2 0,262,
turnover 0,632/j, 24 folds × 3 seeds (moyenne des poids déterministes), 2085 j.
Reproduction exacte sur CUDA : `DIAGNOSTIC.md` (poids sauvegardés).

1. **L'économie est dominée par les coûts.** Décomposition exacte : brut +6,38 bps/j,
   frais −3,79 bps/j (turnover 0,632 × 6 bps), funding **reçu** +3,05 bps/j, net +5,65 bps/j,
   vol 25,8 % → Sharpe brut seul 0,938, net 0,798. Le funding (short high-funding) est
   l'essentiel de l'edge, et les frais en mangent 40 %. C'est le motif « turnover élevé,
   fragile à ×2 » de Millea (2021) et Pigorsch & Schäfer (2021). Il faut diviser le
   turnover par ≈ 3 sans détruire le signal.
2. **Le résultat est un artefact de régime 2020-2021.** Sous-périodes : 2020-09→2022-06
   Sharpe **3,49** (+402 %), 2022-07→2024-06 **−1,54** (−44 %), 2024-07→2026-05 **+0,15**
   (−0,4 %) → 1/3 seulement positive. La politique charge taker (+0,47), low-vol (−0,40),
   funding (−0,35), quasi rien sur ret30 (+0,07) : elle exploite des anomalies qui
   meurent en 2022 (scan simple : taker 2,44 → −0,50 → −0,51 ; carry 2,88 → 0,19 → −0,18),
   alors que le momentum 30 j reste positif dans les 3 sous-périodes (+1,39/+0,74/+0,94,
   Sharpe 0,974, ×2 0,884) et le composite 30/60/90 donne 1,043 / ×2 0,973.
3. **La variance d'entraînement est énorme.** Seeds CUDA individuels : 0,643 / 0,649 /
   −0,392 (ensemble 0,798). Le **même code avec les mêmes seeds sur CPU** (flux RNG
   différent) donne **0,456**, t 1,09, maxDD 0,734, ×2 −0,016. Les Sharpe in-sample par
   seed vont de −2,4 à +4,6. La politique apprise sur 365 jours est dominée par le bruit
   d'exploration ; 3 seeds ne suffisent pas. La littérature (Hambly et al. 2023 ; FinRL)
   recommande plus de seeds, de la régularisation et une validation interne.
4. **Le drawdown n'est pas contrôlé, et les overlays ne suffisent pas.** La pénalité
   `r − 1,0·r²` pèse ≈ 18 % du rendement moyen (E[r²] ≈ 1,8e-4 vs r ≈ 1e-3) : ce n'est
   pas une contrainte de vol. Aucun vol targeting, aucun plafond, aucune pénalité de
   drawdown. Post-hoc sur les poids E01 : lissage κ=0,5 → Sharpe 0,922, DD 0,478,
   ×2 0,641, turnover 0,31 ; vol targeting → dégrade (0,44). Un overlay ne répare pas
   un signal qui meurt en 2022 ; en revanche sur un momentum robuste le vol targeting
   10 % donne Sharpe 1,092, DD 0,223, ×2 0,992, turnover 0,067, 3/3 sous-périodes
   positives. C'est le design cible.
5. **Tuning inexistant et features pauvres.** 40 itérations PPO pleine batch sur le même
   épisode de 365 j = sur-apprentissage au fold ; aucun split interne de validation.
   9 features seulement (ret1/3/7/30, vol7/30, funding z, taker z, qv z) ; il manque
   ret14/60/90, composite momentum, range, funding moyen 7/30, âge, beta BTC, volume
   relatif (20+ features, cf. A1).

## Ce que v2 doit faire (hypothèses à tester, essais pré-enregistrés)

1. **Risk overlay** : vol targeting causal (cible 15–25 % ann., estimation 30 j glissante
   des rendements réalisés de la stratégie, levier plafonné), plafond de concentration
   `|w_i| ≤ c` (5–10 %), pénalité de risque dans la récompense à l'échelle journalière
   (variance / drawdown / HHI).
2. **Turnover** : lissage d'exécution `w_t = w_{t-1} + κ(w*_t − w_{t-1})` (κ 0,2–0,5),
   éventuellement bande de non-trading, persistance α·w_prev ; objectif turnover ≤ 0,2–0,3.
3. **Entraînement robuste** : 5 seeds par fold (au lieu de 3), PPO avec early stopping sur
   validation interne (split 270/88 dans le train), hidden 32, éventuellement acteur
   linéaire en features ; nested tuning dans la fenêtre train uniquement.
4. **Features v2** : ajouter ret14/60/90, vol ratio 7/30, range, funding moyen 7/30,
   log trades, âge, beta BTC, qv relatif 30 j (toutes causales, z cross-section).
5. **Évaluer honnêtement** : chaque configuration évaluée en OOS = un essai pré-enregistré
   (n_trials total cité, DSR recalé), ablations comptées, dispersion inter-seeds rapportée,
   sous-périodes et coûts ×2.
