# OBJECTIVE v2 — OROCHI FX intraday

## Le but

Gagner de l'argent avec un **système de trading systématique IA**, **net de coûts**, validé
**hors échantillon**, sans discrétion et sans dépendre de clients ou de ressources extérieures.
Le cœur du projet est l'**IA** : chaque approche porte un modèle entraîné (les règles pures de
statistique/probabilité ne sont pas des approches).

## Périmètre figé

| élément | valeur |
|---|---|
| Marché | FX (23 paires) + métaux : **XAUUSD, XAGUSD** → **25 instruments** |
| TF | **1h** et **4h** (le 1d est couvert par un autre projet) |
| Horizon de détention | **1 h → 48 h** |
| Split | **DEV ≤ 2021-12-31** ; **HOLDOUT 2022-01-01 → 2026-12-18** |
| Horizons de label | 1h : h ∈ {1, 4, 8, 24} barres ; 4h : h ∈ {1, 2, 6, 12} barres |
| Labels | **L1** rendement forward normalisé (z, variante cross-section) ; **L3** triple-barrière (k=1,5) ; **L5** log-vol future |
| Coûts | Σ |Δw_i| × (½ spread_bps + 0,5 bp slippage) ; stress **×2** |
| Approches | **A1 — MHTN** (temporel) · **A2 — CGAT** (graphe devises) · **A3 — PPO-PF** (RL) |

## Critères d'acceptation (pré-enregistrés)

Un essai « survit » s'il satisfait **tous** ces seuils sur l'OOS **DEV** (walk-forward purgé), net :

| critère | seuil |
|---|---|
| Sharpe net annualisé | ≥ 0,80 |
| t-statistique | ≥ 2,0 |
| DSR (n_trials cumulés OROCHI v2, depuis 0) | ≥ 0,95 |
| maxDD | < 25 % |
| Sharpe à coûts ×2 | ≥ 0,80 |
| baselines battues | TSMOM_5j, TSMOM_20j, random_weights |
| stabilité | ≥ 3 variantes/seeds conformes |
| sous-périodes positives | ≥ 2/3 (1h : 2015-16 / 2017-18 / 2019-21 ; 4h : 2003-08 / 2009-14 / 2015-21) |
| turnover | ≤ 1,0 / jour |
| reproductibilité | même seed → même JSON (au bit près) |
| revue | `REVIEW.md` concordant, 0 bloquant |

**Attention** : le DSR est calculé avec le **n_trials cumulé** du projet (tous essais, échecs compris).

## Hold-out

Ouvert **une seule fois**, pour un candidat unique, après un protocole commité (`docs/HOLDOUT.md`).
Lecture : **CONFIRMÉ** si Sharpe net > 0 et total > 0 · **FORT** si Sharpe ≥ 0,80 · **ÉCHEC** sinon.

## Budgets et règle d'arrêt

- ≤ **20 essais pré-enregistrés** par approche ; ≤ **60** sur le projet ;
- ≤ 4 jours par approche (5 pour A3) ;
- après **3 approches sans candidat** → bilan négatif documenté, arrêt.

## Ce qui est interdit

- lire le hold-out avant l'ouverture officielle ; re-entraîner sur le hold-out ;
- sélectionner un essai sur le test (la sélection d'hyperparamètres se fait en nested, dans le train) ;
- modifier un essai après l'avoir vu ; ignorer un essai échoué dans `n_trials` ;
- publier un chiffre sans rejeu ni revue.
