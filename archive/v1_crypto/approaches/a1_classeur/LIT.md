# A1 « Le Classeur » — Littérature, diagnostic, hypothèses v2

**Conclusion clé.** La littérature *prédit* notre échec v0 : le momentum cross-sectionnel crypto
existe (surtout à l'horizon hebdomadaire et sur les grandes capitalisations), les modèles
d'arbres/ML le captent (IC ~0.05–0.12), **mais** le turnover quotidien et le funding mangent
40–60 % du brut (Cakici et al. 2024 ; Going Stellar 2026) et les drawdowns de momentum sont
concentrés dans les régimes de panique à forte volatilité (Daniel & Moskowitz 2016). Le
diagnostic v0 est conforme : signal brut réel (Sharpe 1.67, t 3.99) mais **poids mal construits**
(déciles de 4 noms, rebalance quotidien, aucune couche de risque). Les 3 leviers v2 sont donc :
(1) construction de poids coût-aware (rangs continus, rebalance 5 j, bande de no-trade),
(2) overlays de risque (vol targeting, beta-neutre BTC, plafond de concentration),
(3) features/Label plus propres (rangs cross-sectionnels, momentum ajusté vol, momentum résiduel,
illiquidité, funding) + tuning imbriqué, ≥ 3 seeds, ablations.

---

## 1. L'effet exploité

Momentum cross-sectionnel : les actifs qui ont le mieux performé sur 1–4 semaines continuent de
surperformer ; on construit un portefeuille dollar-neutre long haut / short bas et on capture le
spread. Dans les crypto-perps : prévisibilité **hebdomadaire** (1–4 semaines) et non mensuelle,
un effet de taille (small caps) qui n'est pas accessible dans un univers top-50 liquide, et un
risque de *momentum crash* dans les rebonds après panique.

## 2. Références

| # | Référence | Ce qu'elle établit | Ce qu'on en tire |
|---|---|---|---|
| R1 | Liu, Tsyvinski & Wu (2022), *Common Risk Factors in Cryptocurrency*, Journal of Finance 77(2), 1133–1177 | 3 facteurs crypto : marché, taille, **momentum**. Long-short momentum 1–4 semaines : 2.7 / 3.3 / 4.1 / 2.5 % par semaine (2014–2018) ; momentum fort chez les **grandes** coins ; reversal à long terme | L'effet existe à l'horizon **hebdomadaire** (h ≈ 5–10 j), pas à 1 jour ; l'univers top-50 est le bon terrain pour le momentum |
| R2 | Liu & Tsyvinski (2021), *Risks and Returns of Cryptocurrency*, Review of Financial Studies 34(6) | Momentum time-series et attention prédisent le marché agrégé ; faible exposition aux facteurs actions/forex | Le marché crypto a une dynamique propre → neutraliser le beta BTC est une couche de risque, pas un détail |
| R3 | Cakici, Shahzad, Będowska-Sójka & Zaremba (2024), *Machine learning and the cross-section of cryptocurrency returns*, IRFA 94, 103244 | 40 caractéristiques, 8 modèles ML, >500 coins 2017–2023 : long-short combiné **2.37 %/semaine, Sharpe annualisé 1.66** ; turnover long-short **78.6–110.8 %/semaine** ; les coûts consomment **~57 % du brut** ; drawdowns **70–80 %** ; pertes hebdo >30 % fréquentes ; alpha concentré sur les coins **petits, illiquides, volatils** ; la complexité modèle paie peu | Le Sharpe brut ~1.7 de v0 est **dans les clous** ; le turnover et le DD sont structurels au quotidien ; dans un univers top-50 liquide, il faut *réduire* la fréquence et *plafonner* le risque |
| R4 | Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine Learning*, RFS 33(5), 2223–2273 | Arbres et réseaux de neurones (shallow, régularisés) > régressions ; l'essentiel du gain vient des features et de la régularisation | GBDT régularisé (feuilles 7–31, min_child ~100, subsample/colsample ~0.8) ; MLP petit (64–32) seulement en second |
| R5 | Microsoft Qlib — Alpha158 + LightGBM (`workflow_config_lightgbm_Alpha158.yaml`) | Recette de référence : 158 facteurs rolling (ROC, MA, STD, BETA, RSQR, RESI, QTLU, RANK, CORR, VMA, WVMA…), label = rendement futur 1–2 j, **LGBM lr 0.0421 / max_depth 8 / num_leaves 210 / colsample 0.8879 / subsample 0.8789 / λ1 205.7 / λ2 581 / 200 rounds**, portefeuille **TopkDropout (topk 50, n_drop 5)** | Template de features (fenêtres 5–60 j : ROC, STD, BETA, RESI, RANK, CORR, volume) ; le **drop-out** (ne remplacer que les sortants du top) est une bande de no-trade qui réduit le turnover ; sélection par IC/RankIC |
| R6 | Daniel & Moskowitz (2016), *Momentum crashes*, JFE 122(2), 221–247 | Les crashes de momentum surviennent dans les **états de panique** (après baisse du marché, vol élevée) ; le momentum est *short volatility* ; **vol scaling dynamique** (exposition ∝ 1/vol réalisée) améliore fortement le Sharpe et réduit les crashes | Le maxDD 0.519 de v0 est un **momentum crash** typique : vol targeting + beta-neutre sont les leviers n°1 pour le DD |
| R7 | Blitz, Huij & Martens (2011), *Residual momentum*, Journal of Empirical Finance 18(3), 506–521 | Le momentum **résiduel** (rendements nettoyés du marché) a un Sharpe ~2× supérieur et une exposition au crash réduite | Ajouter `resi_mom_30` (ret_30 − β·btc_ret_30) et neutraliser le beta |
| R8 | Lopez de Prado (2018), *Advances in Financial Machine Learning* | Purged K-fold + embargo ; labels chevauchants → autocorrélation → t-stat gonflé ; DSR et PBO | Embargo ≥ h (h ≤ 7), DSR sur n_trials cumulé, PBO en diagnostic |
| R9 | Bailey & Lopez de Prado (2014), *The Deflated Sharpe Ratio*, JPM 40(5) | DSR = P(Sharpe réel > 0 | n_trials essais, skew, kurt) | Avec n_trials ≈ 20–30, il faut un Sharpe ≈ 1.5+ pour DSR ≥ 0.95 : c'est le seuil *réel* |
| R10 | Novy-Marx & Velikov (2016), *A taxonomy of anomalies and their trading costs*, RFS 29(1) | Le coût d'une anomalie dépend du **turnover** ; rebalance moins fréquent + bandes de non-trading préservent le net | Rebalance R = 5 j, poids ∝ rang (pas de seuils durs), bande de no-trade |
| R11 | Going Stellar (2026-12-01), *Machine learning on crypto returns: no edge* (blog, pré-enregistré) | 200 perps Binance, 14 features en **rangs**, LightGBM, déciles L/S : IC +0.07 à +0.12 mais net **−43.9 %/an (h=1), −4.7 %/an (h=7)**, t −2.27 / −0.28 ; coûts ×2 pire | **IC ≠ Sharpe net** : sans contrôle du turnover, le signal le plus propre perd de l'argent. Le h=7 est le seul survivant |

## 3. Ce que dit la littérature, en une page

- **Où l'effet existe** : crypto perps liquides, horizon 1–4 semaines (R1) ; large caps (R1) ;
  spreads long-short déciles de 2–4 %/semaine dans les études pré-2022 (R1, R3) ; les modèles
  non linéaires (GBDT, RF, petits MLP) captent le rang mieux que l'OLS (R3, R4) mais la
  complexité ne paie pas au-delà d'un GBDT régularisé (R3).
- **Quand il échoue** : (a) **coûts** — turnover hebdo 79–111 % du long-short, coûts ≈ 57 % du
  brut (R3), et au quotidien le net devient négatif malgré un IC positif (R11) ; (b) **crashes**
  — rebonds violents après panique, le momentum short-vol perd 30–50 % (R6, R3 : DD 70–80 %) ;
  (c) **décroissance post-publication** — le backtest de R3 depuis février 2022 fait −3.4 %/an,
  Sharpe −0.12 ; (d) **micro-caps illiquides** — l'alpha y est concentré, donc non déployable
  (R3) ; (e) **surapprentissage** — n_trials élevé → DSR exigeant (R8, R9).
- **Hyperparamètres typiques** : momentum 7–30 j ; GBDT peu profond (feuilles 8–31, lr 0.03–0.05,
  200–300 arbres, min_child ~100, subsample/colsample 0.8, λ ~ 1–500 — cf. R5) ; MLP (64,32)
  avec standardisation + imputation (R4) ; portefeuille déciles/quintiles value-weighted +
  drop-out (R5) ; rebalance hebdomadaire (R1, R3).
- **Performances publiées** : Sharpe ~1.3–1.7 brut avant coûts (R3), 0.3–0.7 net selon les
  coûts et les modèles (tableaux R3/EFMA) ; DD 70–80 % sur les déciles équipondérés.
- **Coûts** : taker 5 bps + slippage 1 bp par unité de turnover, funding journalier (jugé dans
  COMMON) ; R3 : les coûts prennent ~57 % du brut ; breakeven 45–192 bps.

## 4. Diagnostic de l'échec v0 au regard de la littérature

v0 : 4 essais, meilleur A1-E03 (MLP h=7, déciles) Sharpe net 0.992, t 2.37, DSR 0.912,
maxDD 0.519, ×2 0.468, turnover 1.10 ; primaire A1-E01 (LGBM h=1) 0.744.

| Symptôme v0 | Lecture littérature | Levier v2 |
|---|---|---|
| Brut Sharpe 1.67 (t 3.99) mais net 0.99 | R3 : signal réel, coûts ≈ 40 % du brut ; R11 : IC positif + net négatif = turnover | Poids continus ∝ rang, rebalance R=5 j, bande de no-trade, turnover ≤ 0.4/j |
| Frais 6.59 bps/j = 33 % du brut à turnover 1.10 | R10 : le coût est le turnover, pas le signal | Réduire |Δw| à chaque rebalance (rangs lisses vs déciles durs), R=5 |
| Funding −2.0 bps/j (E03), −8.0 (E01) | R1/R3 : le carry des alts chauds est payé par les longs | Label net de carry (ablation), éviter le top funding |
| maxDD 0.519 (brut 0.369), DD concentré | R6 : momentum crash en régime de panique ; R7 : beta résiduel | Vol targeting 20–30 %, beta-neutre BTC, plafond |w_i| ≤ 0.05 |
| DSR 0.912 à n=4 ; Sharpe 1.0 | R9 : à n≈20–30 il faut ~1.5 | Chercher du Sharpe structurel (turnover, poids, features), pas du réglage |
| MLP n'a pas convergé (150 iters) ; 1 seed | R4 : régularisation/early stopping ; R8 : dispersion | ≥ 3 seeds, early stopping, dispersion rapportée |
| h=1 (primaire) échoue, h=7 marche | R1 : horizon hebdo | h ∈ {5,7}, rebalance aligné ; h ≤ 7 (embargo) |

**Ce qui manque dans v0** : (1) une construction de portefeuille coût-aware ; (2) une couche de
risque ; (3) des features en rangs cross-sectionnels et de risque (vol ajustée, résiduel,
illiquidité, queue) ; (4) un tuning imbriqué ; (5) la réplication multi-seeds ; (6) les ablations.
Tout cela est implémenté en v2 (voir `src/features.py`, `src/portfolio.py`, `src/model.py`,
`src/pipeline_v2.py`) et chaque essai est pré-enregistré avant évaluation.

## 5. Hypothèses v2 (pré-enregistrées dans `trials.jsonl`)

- **H2a (features)** : des features en rangs cross-sectionnels (momentum ajusté vol, résiduel,
  proximité du plus haut, illiquidité Amihud, queue de distribution, funding) élèvent le RankIC
  et le Sharpe brut.
- **H2b (poids)** : des poids linéaires en rang (44 noms, plafonnés) dominent les déciles de 4 noms
  en Sharpe net et en turnover.
- **H2c (turnover)** : rebalance R=5 j + bande réduit les frais de ~6.6 à ≲1.5 bps/j → net proche
  du brut, ×2 ≥ 0.8.
- **H2d (risque)** : vol targeting (20–25 % annualisé) + beta-neutre BTC + plafond 0.05 ramène le
  maxDD sous 0.25 tout en gardant le Sharpe.
- **H2e (modèle)** : GBDT régularisé avec h et capacité choisis par validation imbriquée dans le
  train (jamais sur le test) ; ≥ 3 seeds ; ablation de chaque composant.

**Critère de sélection** (fixé avant les runs) : champion = essai pré-enregistré de Sharpe net OOS
maximal ; verdict GO si et seulement si le champion satisfait TOUS les seuils COMMON (DSR calculé
avec n_trials cumulé de `trials.jsonl`).
