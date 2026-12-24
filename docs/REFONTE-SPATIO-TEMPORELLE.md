# Refonte spatio-temporelle `TCN/Patch → CGAT` — spécification technique (préparation M9)

*Rédigé le 2026-12-24 à partir du diagnostic `reports/DIAG_OROCHI_2026-12.md`. Statut : **spécification**
(non implémentée). Remplace A3 PPO-PF (abandonné en l'état) et corrige les défauts de A1/A2.*

## 0. Constats du diagnostic qui motivent la refonte

1. **IC univariés faibles mais réels, tous de sens mean-reversion** : |IC| max ≈ 0,043 (1h, `ret_1` à
   h=1) ; famille momentum = 0 % de signe positif ; |IC| ≈ 0,02–0,04 aux horizons longs (dd_96,
   base_strength_168, ma_gap_96…). → le signal exploitable est **court terme et contraire**, pas un
   trend.
2. **Décomposition de la loss multitâche** (B1) : sur A1-E01 fold 0, la valid loss baisse
   2,423 → 2,168 : L1 (cible de trading) ne contribue que **−0,057** (−23 % de la baisse), CE(L3)
   **−0,108** (−42 %), MSE(L5) **−0,090** (−35 %) ; sur A2-E01 : L1 −0,142 (16 %), L3 −0,507 (55 %),
   L5 −0,264 (29 %). → **la loss baisse principalement grâce aux têtes auxiliaires** (L3, L5), pas à
   la cible directionnelle.
3. **Colinéarité** : 56 paires |r| > 0,90 (1h, 37 features) / 44 paires (4h, 36 features) : doublons
   `ret_k` ≡ `cs_z_ret_k` (r = 1,000), `parkinson` ≡ `gk` (0,99).
4. **Coûts par actif** : XAGUSD paie 218 bps de frais sur 472 bps de brut (46 %), le retirer fait
   tomber A2-E11 de 0,357 à 0,275 ; la pondération inverse au spread monte à 0,439.
5. **A3 PPO-PF** : aucun essai positif (meilleur −0,02), turnover non maîtrisé → **abandonné en
   l'état**.
6. **Features de régime** jamais fournies au modèle (elles étaient normalisées cross-section, donc
   leur niveau absolu — volatilité panier, dispersion — était supprimé).

## 1. Principe

Un seul flux par instrument combine :
- (a) un **contexte temporel** encodé en patches (séquence de barres),
- (b) des **features de régime globales non centrées** (niveau absolu conservé),
- puis un **bloc relationnel CGAT** (graphe biparti instruments ↔ devises) sur les 25 instruments,
- une **tête unique** : prédiction de `L1cs` (ou rang cross-section), sans L3 ni L5.

La volatilité (L5) sort du réseau supervisé : elle devient un **module de sizing/risque séparé**
(entraîné seul, évalué séparément, appliqué en post-traitement du portefeuille).

## 2. Entrées (shapes exactes)

Pour un fold, un lot = `B` dates d'échantillonnage (stride = h cible, ex. 4 ou 12 barres).

| tenseur | shape | contenu |
|---|---|---|
| `X_patch` | `(B, N=25, T, F_s)` | features spécifiques cross-section normalisées (±3, NaN→0) — **S subset** après screening (voir §6) |
| `X_patch_pos` | `(B, N, T)` | masque de présence (0/1) |
| `G_reg` | `(B, R)` | **features de régime globales NON centrées** : vol panier (moyenne cross-section des vol_24/168), dispersion cross-section (cs_dispersion), corrélation moyenne au panier, VIX (niveau), DXY (log-ret), sessions (sin/cos + flags), spread médian panier, vol réalisée du panier, des %

Encodage :
1. **Patch embedding** : la séquence `(T, F_s)` est découpée en `P` patches de longueur `L`
   (ex. T=48, L=8 → P=6, chevauchement 0) ; chaque patch `p` est projeté
   `e_p = W_p·flatten(patch_p) + b + pos_emb(p)` ∈ `R^d` (d=64) ; masque transitif.
2. **Encodeur temporel** : TCN à convolutions dilatées sur les `P` tokens (`C=64`, 2–3 blocs
   résiduels, dilations 1,2) OU petit Transformer (2 couches, 4 têtes, préférence TCN pour le budget
   CPU/GPU) → `h_i ∈ R^d` (dernier token) par instrument.
   **Injection du régime** : `h_i ← h_i + W_r·G_reg` (projection `R→d`, addée à chaque instrument —
   le régime est partagé, non centré).
3. **Bloc CGAT** : nœuds instruments (25) + nœuds devises (11, embeddings appris), 2 couches GAT
   (2 têtes, d=32 ou 64, residual + LayerNorm, dropout 0.1) ; entrée des nœuds instruments = `h_i`,
   nœuds devises = embeddings + projection de `G_reg` (régime global) ; sortie `z_i ∈ R^d`.
4. **Tête unique** : `ŝ_i = w_o · z_i + b_o` (scalaire). Cible : `y = L1cs_h` (plancher σ) ou
   **rang cross-section** `rank(y)` dans [-1, 1] (cible de choix recommandée : rang, robuste aux
   queues).

## 3. Construction du portefeuille (différentiable)

À chaque date d'échantillonnage t :
`w_t = (ŝ_t − mean_i ŝ_t) / (Σ_i |ŝ_t − mean_i ŝ_t| + ε)`, puis `w_t ← w_t · mask_t`, `w_t` reste
`|w|₁ = 1`, dollar-neutre (`Σ w = 0`), et **ffill** entre les dates d'échantillonnage.

Rendement net par pas (sur la durée `h` barres, exécution open_{t} → open_{t+h} ou close→close
selon la convention retenue — choisir **open_{t+1} → open_{t+1+h}** comme A3 pour éviter le
look-ahead) :
```
r_t^net = Σ_i w_{t,i} · RF_{t,i}  −  Σ_i c_{t,i} · |w_{t,i} − w_{t−1,i}|
c_{t,i} = (½·spread_bps_{t,i} + slippage_bp) / 1e4      # coût **par actif**
```

## 4. Loss différentiable (IC et Sharpe net, avec coût explicite)

Deux variantes au choix (à pré-enregistrer dans la config de l'essai) :

**(a) IC-loss (Pearson) + pénalité de coût**
```
L_IC = − corr_pearson( ŝ, ỹ )  +  λ_c · mean_t Σ_i c_{t,i}·|Δw_{t,i}|·K
```
où `ỹ = rank(y)` centré-réduit (cross-section), `K = 1e4` (échelle bps), `λ_c ∈ {0, 0.5, 1, 2}`
à pré-enregistrer.

**(b) Sharpe net différentiel (sur un lot = B pas)**
```
L_Sh = − √(ppy) · mean_t(r_t^net) / (std_t(r_t^net) + ε)  +  λ_t · mean_t Σ_i c_{t,i}|Δw_{t,i}|·K
```
`ppy = 6240/(h)` (1h) ou `1560/h` (4h). Le coût est déjà dans `r^net` ; `λ_t` optionnel (double
pénalité) ∈ {0, 1} pré-enregistré.

**Anti-effondrement** : normaliser `w` par `Σ|·|` (pas de softmax), `ε=1e-8`, gradient clipping 1.0,
pas de L3/L5 dans la loss.

## 5. Procédure d'entraînement et d'évaluation

- Walk-forward **inchangé** : `purged_folds(dates, h=max_horizons)` (train 2 ans / valid 3 mois /
  test 6 mois ; 9 folds DEV ; purge h+2) ; échantillonnage stride = h cible.
- Early stopping sur la loss de **validation** (patience 3, max 20 epochs), AdamW lr 3e-4, wd 1e-4,
  batch = 64 dates, cosine scheduler optionnel (pré-enregistrer).
- **Ensembling obligatoire** : **5 à 10 seeds** (par ex. seeds 0..4) par essai officiel ;
  prédiction = moyenne des `ŝ` des seeds ; métriques calculées sur cette moyenne.
- Métriques : Sharpe net, brut, ×2, t, DSR (n_trials cumulés — le registre continue à 35),
  maxDD, turnover/jour, frais bps/bar ; IC OOS (Spearman) ; par actif (graphe frais).
- Portes G5–G7 inchangées (seuils identiques : Sharpe ≥ 0,80, t ≥ 2,0, DSR ≥ 0,95, etc.).

## 6. Features candidates (à partir du screening A2)

- Retirer les doublons parfaits (`ret_k` vs `cs_z_ret_k` : garder une seule des deux ; idem
  `parkinson`/`gk`).
- Candidats prioritaires (|IC| élevé et signe stable — mean-reversion) :
  `ret_1`, `ret_2`, `ret_4`, `mom_sharpe_4`, `dd_96`, `dd_168`, `base_strength_168`, `ma_gap_96`,
  `ret_72`, `ret_720`, `bb_pos_96`, `boll_z_96`, `mom_sharpe_168`, `cs_rank_ret_4`, `cs_dispersion_k`,
  `rsi_14` (4h), `base_strength_42` (4h).
- **Features de régime globales non centrées** (nouveau) : `vol_basket`, `dispersion_cs`,
  `corr_basket_mean`, VIX (niveau, shift J+1), DXY (log-ret, shift J+1), sessions, `spread_basket`.
- **Exogènes** (partie C, disponibles dans `data/exog/`, couverture DEV 100 %) : taux 2Y/10Y US,
  10Y DE/JP/GB/CH/CA/AU/NZ/EA (mensuel), VIX, DXY large, S&P 500 proxy, or, argent, WTI, Brent,
  cuivre, COT non-commercial net/OI (USD, EUR, JPY, GBP, CHF, CAD, AUD, NZD, or, argent).
  Le carnet/journalier doivent être alignés avec les règles anti-leakage du manifeste
  (`data/exog/MANIFEST.json`).

## 7. Module de sizing / risque (L5 séparé)

- Entraînement séparé d'un modèle de vol (ex. LightGBM ou petit MLP) : cible `L5` (log-vol future,
  non normalisée cross-section), horizon = h de détention.
- Une fois la vol prédite : `w_t ← w_t · (σ_cible / σ̂_{t,i})` (vol-targeting par actif), puis
  neutralisation et re-normalisation `|w|₁=1`.
- Évaluation séparée : QLIKE / MSE OOS de la vol ; puis impact sur Sharpe net et maxDD.
- Objectif : sortir L5 du multitâche directionnel et l'utiliser pour le risque.

## 8. Portée / étapes

1. M9-A : implémenter `approaches/a4_spatiotemporal/` (dataset patches + régime, modèle
   TCN→CGAT, loss IC/Sharpe, ensembling) + tests unitaires (shapes, causalité, gradient sur le
   coût).
2. Pré-enregistrer 12 essais (E01–E06 1h, E11–E16 4h) dans le registre (n_trials continue à 35) :
   variantes = {loss IC, loss Sharpe}, {h=1/4 barres?}, {λ_c}, {avec/sans exogènes}, {régime
   seul / complet}, seeds ensemble.
3. Évaluer 9 folds ; comparer aux baselines S0 et aux diagnostics (IC OOS, net).
