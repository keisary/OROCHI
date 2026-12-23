# DUKA — Pré-enregistrement (figé AVANT toute évaluation de P&L)

Date UTC : 2026-12-23. Worktree `D:/OROCHI/.worktrees/duka_deep`, branche `deep/duka`.
Ce document et `trials.jsonl` sont commités **avant** le premier backtest.

## 1. Split (figé)
- **DEV** : 2003-05-04 → 2018-12-31 (inclus). Toute évaluation, tout chiffre du rapport
  porte sur DEV uniquement.
- **HOLDOUT** : 2019-01-01 → 2026-12-19. Jamais lu (ni features, ni labels, ni métriques).
  Le code coupe le panel à `ts <= 2018-12-31` dès la lecture (`load_dev_panel`).

## 2. Données et nettoyage (causal, par barre)
Panel `duka_1d` (bid close, ask_close, spread, volume). Une barre est **valide** si :
OHLC positif et cohérent (`high >= max(open,close)`, `low <= min(open,close)`,
`high/low - 1 <= 50 %`), `0 <= spread`, `spread/close <= 200 bps`,
`|ask_close/close - 1| <= 2 %`, et `|close / dernier close valide - 1| <= 20 %`
(après 3 rejets consécutifs, ré-ancrage sur le close courant pour un mouvement
persistant). Une barre invalide = barre manquante (close ffilled pour les rendements ;
poids gelé 10 dates puis sortie). Constat de diagnostic (aucun P&L calculé) : prints
corrompus sur USDZAR (échelles alternées 2003), USDDKK/USDHKD/USDMXN (sentinelle
1.2738 les 2010-10-01/08), ITA/EUS/ESP/AUS (spreads négatifs/ > 200 bps), crypto CFD
(spreads 22-810 bps), BUND/UKGILT/USTBOND (historique court, vol anormalement basse).

## 3. Univers (filtre de coût pré-enregistré, DEV uniquement)
Écran statique sur DEV : `n_valid >= 500` barres (~2 ans), `invalid_frac <= 1 %`,
médiane du spread relatif `<= 10 bps`, volatilité annualisée (√252) dans `[4 %, 40 %]`.
→ **48 instruments** : 36 FX, 9 indices (USA30, USA500, USATECH, FRA, DEU, GBR, CHE, JPN,
HKG), 1 métal (XAUUSD), 2 énergies (LIGHT, BRENT). Aucune obligation ne passe
(BUND 680 barres mais vol 1,8 % → exclue ; UKGILT/USTBOND trop courts).
Univers **causal** à chaque date t : barre valide à t, ≥ 253 barres valides d'historique,
médiane glissante 252 j (min 126) du spread ≤ 10 bps. Nombre actif moyen : 29,8
(13 en 2005 → 43 en 2018).

## 4. Coûts (pré-enregistrés)
Coût du jour t = Σ_i |w_{t,i} − w_{t−1,i}| × (0,5 × spread_bps_{t,i} + 0,5) / 10 000,
avec `spread_bps_{t,i} = spread_{t,i}/close_{t,i} × 10 000` (jour t, connu à la clôture),
`spread` ffilled si barre absente, fallback 25 bps. Pas de funding (spot/CFD).
**Stress ×2** : demi-spread et slippage doublés. Slippage pré-enregistré : **0,5 bp**.

## 5. Moteur
- Signal et poids à la clôture de t (info ≤ t) ; rendement appliqué t → t+1
  (`close[t+1]/close[t] − 1`), coût sur `|Δw_t|`, convention standard OROCHI.
- Sharpe annualisé ×√252 (`summarize_metrics(..., periods=252)`), t de Student, maxDD,
  turnover moyen `mean Σ|Δw|`, DSR Bailey-López de Prado avec
  `n_trials = 115 (cumul projet) + n_nouveaux essais DUKA`.
- Sous-périodes de robustesse : 2003-2008, 2009-2013, 2014-2018 (positif ≥ 2/3).
- Seuils GO (OBJECTIVE.md) : Sharpe net ≥ 0,8 ; t ≥ 2 ; DSR ≥ 0,95 ; maxDD < 0,25 ;
  Sharpe ×2 ≥ 0,8 ; turnover ≤ 1,0/j ; positif ≥ 2/3 sous-périodes ; ≥ 3 variantes
  pré-enregistrées avec dispersion ; bat TSMOM 12m et equal-weight long-only.

## 6. Signaux et construction de portefeuille
- Rendements passés `r_H = close[t]/close[t−H] − 1` pour H ∈ {1, 5, 21, 63, 126, 252}.
- Score principal (signe) : moyenne des `sign(r_H)` sur H ∈ {5, 21, 63, 126, 252}.
- Score z (variante) : moyenne de `clip(r_H / (σ_t √(H/252)), −2, 2)/2`, σ_t = vol EWMA.
- Vol : EWMA span 63 (min 42), annualisée √252, plancher 4 %, plafond 80 %.
- Poids bruts `u_i = score_i / σ_i`. Échelle `k_t` = vol cible / vol ex-ante du
  portefeuille `sqrt(u' Σ_t u)`, Σ_t = covariance échantillon 63 j annualisée des
  rendements, calculée sur les instruments éligibles à t (causale).
  Cible principale **10 %** (√252). Plafond par instrument **8 %** du capital ; plafond
  brut **3×**.
- Bande de non-trading : `|w*_i − w_i| <= 0.5/50 = 1 %` → on garde `w_i` (entrées et
  sorties totales toujours exécutées). Rebalancement quotidien par défaut.
- Si barre absente : poids gelé 10 dates puis 0. Univers recalculé chaque jour.

## 7. Essais pré-enregistrés (18, ids DUKA-E01..E18 ; total projet = 115 + 18 = 133)

| id | rôle | définition |
|---|---|---|
| DUKA-E01 | baseline 1 | TSMOM 12 mois : signe de `r_252` seul, même risk overlay que V1 (cible 10 %, cov, cap 8 %, bande 0,5) |
| DUKA-E02 | baseline 2 | equal-weight long-only : `w_i = 1/N_t` sur l'univers éligible, sans vol targeting, bande 0 |
| DUKA-E03 | **candidat principal V1** | score signe multi-horizons {5,21,63,126,252}, risk overlay ci-dessus |
| DUKA-E04 | variante V2 | score z-score continu (borné ±2) |
| DUKA-E05 | variante V3 | signe multi-horizons + stop-loss : position annulée si `sign(score)·r_21 < −10 %` |
| DUKA-E06 | variante V4 | signe multi-horizons centré transverse (dollar-neutre par date) |
| DUKA-E07 | variante V5 | rebalancement hebdomadaire (toutes les 5 dates) + bande 0,5 |
| DUKA-E08 | variante V6 | cible de vol 8 % (au lieu de 10 %) |
| DUKA-E09 | ablation | sans vol targeting temporel : échelle constante = médiane de `k_t` de V1 |
| DUKA-E10 | ablation | sans corrélations : `k_t` diagonal (vol seule) |
| DUKA-E11 | ablation | sans plafond par instrument (`w_cap` effectif 10 = off) |
| DUKA-E12 | ablation | sans bande de non-trading (bande 0) |
| DUKA-E13 | ablation | retire l'horizon 252 ({5,21,63,126}) |
| DUKA-E14 | ablation | retire l'horizon 63 ({5,21,126,252}) |
| DUKA-E15 | ablation | horizons lents seulement {63,126,252} |
| DUKA-E16 | ablation | horizons courts seulement {5,21} |
| DUKA-E17 | ablation | tous les horizons {1,5,21,63,126,252} (ajoute 1 j) |
| DUKA-E18 | nested | walk-forward purgé dans DEV : train 756 / test 252 / embargo 5 ; grille score∈{signe,z} × bande∈{0, 0.5, 1.0} × fréquence∈{1, 5} = 12 configs ; sélection = Sharpe net sur train ; appliqué au test ; OOS = union des fenêtres test |

Notes :
- DUKA-E03 est **le candidat principal** (choix a priori, pas le meilleur après coup).
  Les variantes E04-E08 servent la réplication (≥ 3 variantes, dispersion min/max) ;
  E09-E17 sont des ablations diagnostiques ; E18 est la sélection nested.
- Aucun autre essai ne sera ajouté sauf nécessité documentée (et pré-enregistré avant
  évaluation) ; budget ≤ 40.
- Aucune évaluation de P&L n'a été lancée avant ce commit.

## 8. Règle de verdict
GO si et seulement si DUKA-E03 passe **tous** les seuils (avec n_trials total = 133),
reste positif sur ≥ 2/3 sous-périodes, la dispersion des variantes est cohérente (≥ 3
variantes pré-enregistrées) et les chiffres sont reproductibles via `run.py`. Sinon
NO-GO (non concluant), avec chiffres, ablations et raisons.

## 9. Addendum — batch 2 (pré-enregistré APRÈS le round 1, avant l'évaluation de E19-E22)
Constat du round 1 (E01-E18, DEV seulement) : Sharpe **brut** ≈ 0 pour les signaux TSMOM
(12m : −0,005 ; multi-horizons : −0,11), univers dominé par les FX (36/48), turnover
élevé (0,40/j pour V1) et coûts 1,3-4,7 %/an. Quatre essais supplémentaires sont
pré-enregistrés avant leur évaluation pour tester les explications concurrentes :
- **DUKA-E19 (V8 non-FX)** : mêmes signaux/overlay que V1 sur les 12 instruments non-FX
  (9 indices, XAU, LIGHT, BRENT) → le drag vient-il des FX ?
- **DUKA-E20 (V9 weekday)** : calendrier lun-ven (supprime samedi/dimanche, barres fines
  ~130/jour) → les horizons en lignes redeviennent 1/3/6/12 mois ; le bruit week-end
  détruit-il le signal ?
- **DUKA-E21 (V10 XSMOM)** : momentum transverse 12 mois (terciles haut/bas, 0 sinon),
  rebalancement mensuel → le momentum existe-t-il en transverse ?
- **DUKA-E22 (V11 slow monthly)** : horizons lents {63,126,252}, rebalancement mensuel,
  bande 1,0/50 → le brut ~0 peut-il devenir positif net par réduction du turnover ?

n_trials devient 115 + 22 = **137** ; DSR de tous les essais recalculé avec n_trials = 137.
Le candidat principal reste DUKA-E03 (a priori). Ces essais sont des diagnostics/variantes
supplémentaires, comptés dans n_trials.

## 10. Addendum — batch 3 (pré-enregistré avant évaluation)
Round 2 (E19-E22) : E19 (non-FX, multi-horizons) est pollué par les horizons 5/21 j
négatifs ; E22 (lents + mensuel, tout l'univers) est le meilleur net (+0,085) mais noyé
par les 36 FX ; E21 (XSMOM) +0,088. Un dernier essai combine non-FX + horizons lents +
mensuel : **DUKA-E23 (V12)**, mêmes données/coûts, pré-enregistré avant évaluation.
n_trials devient 115 + 23 = **138**. Décision : si E23 reste < 0,8 (attendu 0,2-0,4 au
mieux), le chantier est déclaré non concluant (NO-GO) et documenté.

