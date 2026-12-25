# OROCHI v3 — PORTE 4 : validation statistique, régimes causaux & décision Go/No-Go

Date : 2026-12-25 · Périmètre : **DEV 2015-01-01 → 2021-12-31 uniquement** · **hold-out 2022-01-01 → 2026-12-18 intact, jamais lu**
· `registry/trials.jsonl` inchangé (35 essais v2) · aucun DL lourd (pas de TFT/TCN/Transformer).
JSON complet : `reports/v3/gate4_results.json` (+ fichiers par étape `gate4_*.json`).

---

## Verdict final : **NO-GO**

Aucun candidat ne franchit les 5 critères cumulatifs. Le meilleur (`CAD · TOM · London fix post-4h`, règle fixe sans ML) échoue sur **deux** d'entre eux :

| Critère | Valeur mesurée (OOS 2018–2021, WF purgé) | Verdict |
|---|---|---|
| Net OOS > 0 et `t_net ≥ 2,0` | net **+3,25 bps/trade**, `t_net = 1,999` (< 2,00) | ✗ (limite, 1,9992) |
| Stress ×2 > 0 | **+1,45 bps** | ✓ |
| ≥ 3 années positives / 4 | **3/4** (2018 −1,21 · 2019 +1,23 · 2020 +9,93 · 2021 +3,07) | ✓ |
| Survie tests multiples (DSR ≥ 0,90 ou FDR ≤ 10 %) | **DSR = 0,000** (SR 0,115 vs SR0 0,410, N=543) · BH q = 0,288 | ✗ |
| Gain clair vs buy-and-hold / règle M0 | oui (B&H EURUSD : Sharpe −0,20) mais M0 = règle fixe | ✓/— |

→ **PASS impossible**. Recommandation : **clôturer la piste OROCHI intraday 1h Dukascopy sans ouvrir le hold-out** (protocole 5 points en §4.5).

**Résumé en une phrase** : après réconciliation et correction d'un bug d'alignement, il ne reste **aucun signal tradable net de coûts** qui survive à la purge walk-forward, aux coûts ×2 et à la correction pour tests multiples (N = 543 essais cumulés).

---

## 4.0 — Assainissement des 2 points ouverts de la Porte 3

### 4.0.1 Réconciliation exacte de `CAD · TOM · London 16:00 fix · [fix → fix+4h]`

Source : `data/v3/labels_fixing_cad_tom_post4h.parquet` (n = 252). JSON : `gate4_assainissement.json`.

| Statistique | Valeur |
|---|---:|
| n | 252 (36/an, 7 ans) |
| brut moyen / médian (bps) | **4,637** / 2,902 |
| coût exact moyen / médian | **1,759** / 1,733 |
| **net moyen / médian** | **2,877** / 0,848 |
| **net stress ×2 moyen** | **+1,118** |
| t-stat NW(1) brut / net / net×2 | 3,127 / **1,943** / 0,756 |
| win rate brut / net | 56,7 % / 52,0 % |
| Sharpe annualisé (36 évt/an) | 0,69 |
| maxDD (cumul net) | −187,6 bps |

Stabilité annuelle (net moyen, bps) :

| 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 |
|---:|---:|---:|---:|---:|---:|---:|
| +0,35 | +7,99 | −1,20 | −1,21 | +1,23 | +9,93 | +3,07 |

**Explication de l'écart** : le tableau exécutif de la Porte 2 affichait `stress ×2 = −0,54` — c'était une **erreur de transcription** (aucun calcul ne donne ce chiffre). La formule est `brut − 2 × coût = 4,6366 − 2 × 1,7592 = +1,1182`, valeur confirmée par le parquet (`net_stress2_bps` moyen = 1,1182) **et** par le JSON `gate2_fixings.json` (`net_stress2_bps: 1.1182`). **Chiffre de référence corrigé : +1,12 bps.** Le rapport `OROCHI_V3_GATES_1_3.md` a été corrigé.

### 4.0.2 Test du signe inversé — EUR asymétrie (Breedon-Ranaldo)

EURUSD seul (spread médian 0,27 bps). Session domestique Berlin 08:00→17:00 ; hors session 17:00→08:00 J+1.
Coût par jambe : 0,5·(spread entrée + spread sortie) + 1,0 bp. JSON : `gate4_assainissement.json` ; labels : `data/v3/labels_asym_eur_signflip.parquet` (1 764 lignes).

| Variante | n | brut (bps/j) | coût | **net** | stress ×2 | t brut | **t net** | Sharpe ann. | maxDD (bps) | ans + |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Short EUR dom.** (08→17) | 1 815 | +2,60 | 1,27 | **+1,34** | +0,07 | 2,59 | 1,36 | 0,53 | −1 359 | 6/7 |
| **Long EUR hors sess.** (17→08 J+1) | 1 764 | +2,29 | 1,27 | **+1,02** | −0,25 | 3,36 | 1,50 | 0,56 | −877 | 6/7 |
| **Combinée** (2 rotations/j, short dom + long for) | 1 764 | +4,73 | 2,54 | **+2,19** | **−0,35** | 3,80 | **1,76** | 0,69 | −1 278 | 5/7 |
| Buy & hold EURUSD (clôtures 17:00, journalier) | 1 758 | −0,60 | — | — | — | — | — | **−0,20** | −1 717 | — |

Détail annuel de la combinée (net, bps/j) : 2015 +4,37 · 2016 +6,08 · 2017 −1,04 · 2018 +3,25 · 2019 +0,90 · 2020 +3,86 · 2021 −1,81.
Lecture : la stratégie inversée **bat massivement le buy-and-hold** (Sharpe 0,69 vs −0,20 ; maxDD −1 278 vs −1 717) mais **ne survit pas au stress ×2 (−0,35)** et `t_net = 1,76 < 2,0` → insuffisant. Test unitaire ajouté (`test_eur_asym_signflip_recalc_5_dates`, 5 dates réelles).

---

## 4.1 — Exécution du spillover `USA500 séance → Europe J+1` (fenêtres & proxies)

### ⚠️ Correction d'alignement (avant tout)

Le chiffre de la Porte 2 (`corr +0,1612, t 4,51, n 764`) était **biaisé** : `study_leadlag.py` faisait `shift(-1)` sur un index union de jours calendaires, ce qui **éliminait les paires vendredi US → lundi Europe** (le samedi/dimanche étant dans l'index). Avec l'alignement propre (date de bourse berlinoise suivante) :

| | n | corr |
|---|---:|---:|
| Alignement propre, tous jours | 959 | **+0,0738** |
| lundi US → mardi | 184 | +0,3139 |
| mardi → mercredi | 198 | +0,2622 |
| mercredi → jeudi | 194 | +0,0191 |
| jeudi → vendredi | 196 | +0,0189 |
| **vendredi US → lundi** | 187 | **−0,2498** |

DEU 08:00→10:00 (fenêtre du chiffre initial) : tous jours n=959, brut 2,59, coût 3,90, **net −1,31** ; lun–jeu seuls n=772, brut 4,16, coût 3,91, **net +0,25** ; vendredi n=187, brut −3,87, **net −7,76**.
→ Le « spillover » était en grande partie un artefact : la corrélation positive n'existe que lun→jeu et s'annule sur l'alignement complet.

### Variantes testées (signal `sign(USA500 NY 10→16)`, J+1, 7 cibles × 4 fenêtres × 2 variantes = 56)

Extrait (variante `sign`, fenêtre locale ; `volz` = position `clip(r_us/σ_20j, ±2)`), JSON `gate4_spillover.json` :

| Cible | Fenêtre locale | corr | n | brut | coût | net | stress×2 | t net | ans + |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EURUSD | 09→16 | +0,048 | 1 683 | 1,93 | 1,30 | **+0,62** | −0,68 | 0,73 | 6/7 |
| EURUSD | 10→17 | +0,044 | 1 682 | 1,11 | 1,25 | −0,14 | −1,39 | −0,16 | 3/7 |
| GBR.IDX-GBP | 10→16 | +0,054 | 1 717 | 1,74 | 2,61 | −0,87 | −3,48 | −0,63 | 4/7 |
| AUDJPY | 10→17 | +0,039 | — | 1,22 | 1,88 | −0,66 | −2,54 | −0,66 | 5/7 |
| DEU.IDX-EUR | 08→12 | −0,111 | 947 | −0,23 | 3,88 | −4,11 | — | −1,87 | 4/5 |
| DEU.IDX-EUR | 09→12 | −0,071 | 1 733 | −0,51 | 2,13 | −2,64 | — | −1,76 | 4/7 |
| DEU.IDX-EUR | 09→16 | −0,017 | 1 733 | 0,35 | 2,14 | −1,80 | — | −0,93 | 5/7 |
| DEU.IDX-EUR | 10→17 | −0,005 | 1 733 | −0,01 | 2,10 | −2,11 | — | −1,16 | 5/7 |

**Retenus par le filtre `brut > coût` ou `t_net ≥ 1,5`** : EURUSD 09→16 sign (net +0,62, t 0,73) ; GBR.IDX-GBP 09→16 volz (net +0,47, t 0,30) ; GBR.IDX-GBP 10→16 volz (net +0,76, t 0,51). Aucun n'atteint `t_net ≥ 1,5`.
→ **Conclusion 4.1** : le signal structurel fort n'existe plus après correction ; les fenêtres moins chères ne sauvent pas un brut trop faible (EURUSD : brut 1,93 vs coût 1,30 → net 0,62). Les 3 variantes retenues passent en 4.2 (EURUSD 09→16 uniquement ; les volz GBR sont citées pour mémoire).

---

## 4.2 — Walk-forward purgé annuel & régimes strictement causaux

Split expansif : train 2015–2017 → test 2018 ; … ; train 2015–2020 → test 2021.
Purge : `train.exit_utc ≤ test_start − 1h`. Seuils de régime (médiane de VR5 / PE4 / Hurst) calculés **uniquement sur le fold d'entraînement** puis figés. JSON : `gate4_walkforward.json`.

| Candidat | Variante | n OOS | brut | coût | **net** | stress ×2 | **t net** | Sharpe | maxDD | ans + (détail 2018→2021) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **CAD TOM post4h** | **non filtré** | 144 | 5,05 | 1,80 | **3,25** | **+1,45** | **2,00** (1,999) | 0,96 | −149 | 3/4 : −1,21 / +1,23 / +9,93 / +3,07 |
| | règle Porte 2 (PE4 bas) | 69 | 5,97 | 1,81 | **4,16** | +2,35 | 1,73 | 0,80 | −87 | **4/4** : +0,79 / +2,78 / +10,47 / +4,25 |
| | meilleur filtre (Hurst haut, explor.) | 43 | — | — | 7,61 | — | 2,24 | — | — | 1/2 |
| **EUR asym. comb.** | non filtré | 1 021 | 4,13 | 2,55 | 1,58 | −0,98 | 1,15 | 0,63 | −1 189 | 3/4 |
| | meilleur filtre (VR5 haut, explor.) | 607 | — | — | 4,56 | — | 2,34 | — | — | 3/4 |
| **Spillover EURUSD 09→16** | non filtré | 984 | 2,41 | 1,28 | 1,13 | −0,15 | 1,22 | 0,61 | −573 | **4/4** |
| | règle Porte 2 (VR5 bas) | 524 | 3,17 | 1,28 | 1,88 | +0,60 | 1,56 | — | — | 3/4 |
| CHF Frankfurt pre-2h | non filtré | 1 038 | 1,17 | 2,06 | **−0,89** | −2,94 | −1,59 | −0,80 | −1 389 | 1/4 |
| | meilleur filtre (Hurst haut, explor.) | 414 | — | — | +0,53 | — | 0,63 | — | — | 2/4 |
| EUR London post-4h | non filtré | 1 038 | 0,49 | 1,25 | **−0,76** | −2,02 | −1,34 | −0,69 | −1 232 | **0/4** |
| | meilleur filtre (VR5 haut, explor.) | 612 | — | — | +0,30 | — | 0,41 | — | — | 3/4 |

Lecture : **seul CAD TOM (règle fixe, sans filtre) atteint `t_net = 2,00`** — et de justesse (1,9992). Le filtre de régime de la Porte 2 (PE4 bas) améliore le net (4,16) et donne 4/4 ans mais **baisse** le t (1,73, n=69). Filtrer sur d'autres régimes = data-mining (seuils explorés 6 par candidat).

---

## 4.3 — Modèles ultra-parcimonieux vs règle fixe (OOS 2018–2021)

Features causales : `sig_z` (signal standardisé), `σ_t` (vol 96 h), `spread_bps` entrée, `VR5`, `PE4`, `Hurst`.
**M0** règle fixe (tous les événements) · **M1** Ridge(α=10) sur `net_ret_bps` + Logistic(L2) sur `beats_cost` (entrée si p>0,5) · **M2** LightGBM (`max_depth=2`, `num_leaves=4`, `min_child_samples=30`, `alpha=1`, `lambda=5`, 5 seeds moyennés, entrée si E[net]>0) · **M3** GARCH(1,1) MLE sur rendements journaliers → taille = `min(1, σ_train/σ_hat)`, abstention si `σ_hat > q80(train)`.
JSON : `gate4_models.json`.

| Candidat | Modèle | trades | couv. | brut | coût | **net/trade** | stress ×2 | **t net** | Sharpe | maxDD | ans + |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **spill EURUSD 09→16** | M0 | 984 | 1,00 | 2,41 | 1,28 | 1,13 | −0,15 | 1,22 | 0,61 | −573 | 4/4 |
| | M1 Ridge | 652 | 0,66 | 2,30 | 1,30 | 1,00 | −0,29 | 0,85 | 0,42 | −388 | 3/4 |
| | M1 Logistic | 546 | 0,56 | 2,93 | 1,30 | 1,62 | +0,32 | 1,19 | 0,59 | −344 | 3/4 |
| | **M2 LightGBM** | 548 | 0,56 | 3,32 | 1,29 | **2,02** | +0,73 | **1,50** | 0,76 | −383 | 3/4 |
| | M3 GARCH | 984 | 1,00 | 2,58 | 1,03 | 1,55 | +0,53 | **1,95** | 0,97 | −486 | 4/4 |
| **eur_asym comb** | M0 | 1 021 | 1,00 | 4,12 | 2,55 | 1,57 | −0,97 | 1,15 | 0,63 | −1 189 | 3/4 |
| | M1 Ridge | 703 | 0,69 | 3,99 | 2,55 | 1,44 | −1,11 | 0,82 | 0,46 | −1 011 | 2/4 |
| | M1 Logistic | 791 | 0,78 | 4,79 | 2,56 | 2,24 | −0,32 | 1,38 | 0,75 | −1 011 | 3/4 |
| | M2 LightGBM | 686 | 0,67 | 4,50 | 2,54 | 1,96 | −0,58 | 1,13 | 0,61 | −1 182 | 3/4 |
| | M3 GARCH | 1 021 | 1,00 | 3,19 | 2,05 | 1,15 | −0,90 | 0,94 | 0,51 | −1 053 | 3/4 |
| **chf pre2h** | M0 | 1 038 | 1,00 | 1,17 | 2,06 | −0,89 | −2,94 | −1,59 | −0,80 | −1 389 | 1/4 |
| | M1 Ridge | 333 | 0,32 | 1,31 | 2,00 | −0,70 | −2,70 | −0,75 | −0,37 | −449 | 2/4 |
| | M1 Logistic | 222 | 0,21 | 0,60 | 2,03 | −1,43 | −3,46 | −1,13 | −0,60 | −467 | 1/4 |
| | M2 LightGBM | 242 | 0,23 | 1,22 | 2,04 | −0,82 | −2,86 | −0,78 | −0,40 | −390 | 1/4 |
| | M3 GARCH | 1 038 | 1,00 | 1,15 | 1,64 | −0,49 | −2,13 | −1,02 | −0,50 | −906 | 1/4 |
| **eur post4h** | M0 | 1 038 | 1,00 | 0,49 | 1,25 | −0,76 | −2,02 | −1,34 | −0,69 | −1 232 | 0/4 |
| | M1 Ridge | 426 | 0,41 | 1,07 | 1,25 | −0,18 | −1,43 | −0,19 | −0,09 | −494 | 2/4 |
| | M1 Logistic | 322 | 0,31 | 1,00 | 1,25 | −0,25 | −1,49 | −0,23 | −0,12 | −402 | 2/4 |
| | M2 LightGBM | 499 | 0,48 | 0,42 | 1,25 | −0,83 | −2,08 | −1,01 | −0,52 | −586 | 1/4 |
| | M3 GARCH | 1 038 | 1,00 | 0,05 | 1,00 | −0,96 | −1,96 | −1,88 | −0,96 | −1 270 | 0/4 |
| **CAD TOM post4h** (n=252, règle fixe) | M0 | 144 | 1,00 | 5,05 | 1,80 | **3,25** | **+1,45** | **2,00** | 0,96 | −149 | 3/4 |
| | M1 Ridge | 64 | 0,44 | 6,77 | 1,85 | 4,92 | +3,06 | 1,77 | 1,02 | −117 | 3/3 |
| | M1 Logistic | 35 | 0,24 | 12,18 | 1,86 | 10,32 | +8,47 | 2,60 | 1,74 | −87 | 2/2 |
| | M2 LightGBM | 65 | 0,45 | 6,14 | 1,84 | 4,30 | +2,46 | 1,53 | 0,91 | −143 | 2/3 |
| | M3 GARCH | 108 | 0,75 | 5,09 | 1,45 | 3,64 | +2,19 | 1,99 | 1,12 | −130 | 3/3 |

Lecture : **aucun modèle ne dépasse le t net de M0 de façon crédible** sur `spill` (M2 2,02/t 1,50 ; M3 1,55/t 1,95) ni sur `eur_asym` (M1 Logistic 2,24/t 1,38). Le M1 Logistic sur `CAD TOM` affiche t 2,60 mais sur **35 trades et 2 années seulement** (n=35, ans+ 2/2) → non évaluable. M0 reste la référence, et seule CAD TOM M0 atteint t_net ≈ 2,00.

---

## 4.4 — Correction des tests multiples & critère Go/No-Go

### Comptage honnête de N

| Source | Nb de tests |
|---|---:|
| Porte 2 — fixings principaux (3 fixes × 8 devises × 5 fenêtres = 120 théoriques, 80 avec stats exploitables) | 80 |
| Porte 2 — sous-échantillons TOM/QE | 128 |
| Porte 2 — ITSM (16 actifs × 2 signaux × 2 cibles) | 64 |
| Porte 2 — lead-lag (6 sources × 7 cibles × 3 lags = 126 + 4 ouvertures) | 130 |
| Porte 2 — asymétrie (8 devises) | 8 |
| Porte 2 — gating (2 mécanismes × 7 régimes) | 14 |
| **Sous-total Porte 2** | **424** |
| Porte 4 — EUR asymétrie (3 variantes) | 3 |
| Porte 4 — spillover (7 cibles × 4 fenêtres × 2 variantes) | 56 |
| Porte 4 — walk-forward (5 candidats × 7 variantes) | 35 |
| Porte 4 — modèles (5 candidats × 5 modèles) | 25 |
| **Sous-total Porte 4** | **119** |
| **N cumulé** | **543** |

### Benjamini-Hochberg (FDR 10 %) sur les tests Gate 4 (candidats principaux)

| Test | t net | n | p | q-BH | FDR 10 % |
|---|---:|---:|---:|---:|---|
| wf:eur_post4h:vr5_low | −2,62 | 426 | 0,0091 | 0,283 | ✗ |
| wf:chf_pre2h:hurst_low | −2,50 | 624 | 0,0127 | 0,283 | ✗ |
| model:cad_tom:M1_logistic | 2,60 | 35 | 0,0137 | 0,283 | ✗ |
| wf:eur_asym:vr5_high | 2,34 | 607 | 0,0196 | 0,288 | ✗ |
| wf:cad_tom:hurst_high | 2,24 | 43 | 0,0304 | 0,288 | ✗ |
| wf:cad_tom:unfiltered | 2,00 | 144 | 0,0474 | **0,288** | ✗ |
| model:cad_tom:M3_garch | 1,99 | 108 | 0,0491 | 0,288 | ✗ |
| model:spill:M3_garch | 1,95 | 984 | 0,0515 | 0,288 | ✗ |

**Aucun test Gate 4 ne passe FDR 10 % (min q = 0,283).**

### Deflated Sharpe Ratio (N = 543, Var(SR) pool = 0,0177, SR0 = 0,410)

| Candidat | SR par trade | SR0 | **DSR** | Seuil 0,90 |
|---|---:|---:|---:|---|
| CAD TOM post4h | 0,115 | 0,410 | **0,000** | ✗ |
| EUR asym comb | 0,044 | 0,410 | **0,000** | ✗ |
| Spillover EURUSD 09→16 | 0,015 | 0,410 | **0,000** | ✗ |

→ Après 543 essais cumulés, un Sharpe par trade de 0,115 (≈ 0,96 annualisé sur 36 évt/an) est **très en dessous** du seuil de déflation (0,410) : le résultat est indistinguable du maximum attendu du bruit.

### Critères cumulatifs PASS (rappel) — évaluation

| Critère | CAD TOM (M0) | EUR asym (M0) | Spillover (M0) | CHF pre2h | EUR post4h |
|---|---|---|---|---|---|
| Net OOS > 0 et t_net ≥ 2,0 | t = 1,999 ✗ (limite) | 1,15 ✗ | 1,22 ✗ | −1,59 ✗ | −1,34 ✗ |
| Stress ×2 > 0 | ✓ (+1,45) | ✗ (−0,98) | ✗ (−0,15) | ✗ | ✗ |
| ≥ 3 ans positifs / 4 | ✓ (3/4) | ✓ (3/4) | ✓ (4/4) | ✗ (1/4) | ✗ (0/4) |
| DSR ≥ 0,90 ou FDR ≤ 10 % | ✗ (0,000 / 0,288) | ✗ | ✗ | — | — |
| Gain vs B&H / règle triviale | ✓ (vs B&H) | ✓ | ✓ | — | — |

**Aucun candidat PASS.** → **NO-GO**.

---

## 4.5 — Protocole 5 points (si tout échoue)

1. **Données** : panneau 1h DEV propre (39 instruments, QA 0 doublon/NaN/spread≤0), spreads réels mesurés par heure locale, exogènes causales déjà vérifiées ; couverture DEV 0,48–0,95. Pas de trou ni de fuite détectés. Les coûts (0,3–4 bps selon actif) sont le facteur limitant principal : les effets bruts (1–6 bps) sont du même ordre.
2. **Features** : le screening de la Porte 2 (univarié, |IC| ≤ 0,02 à 48 h) et les features causales de régime (VR5, PE4, Hurst) ne produisent pas de combinaison stable hors échantillon ; le spillover le plus prometteur s'est révélé être un artefact d'alignement (corr 0,074, non tradable net).
3. **Labels** : cibles correctement alignées sur l'exécution réelle (entrée/sortie exactes, coût spread réel + 1 bp), plancher σ, purge testée ; recalcul manuel vérifié sur 5 exemples par label.
4. **Calibration / coûts** : walk-forward purgé annuel (4 folds OOS), médianes de régime calculées sur le train seul, stress ×2, GARCH causal ; aucun modèle (Ridge, Logistic, LightGBM, GARCH) ne bat M0 ; les t-stats ne dépassent jamais 2,0 sur OOS ; DSR = 0.
5. **Littérature** : les effets étudiés (fixings WMR, ITSM, asymétrie de sessions, lead-lag cross-asset, spillover US→EU) sont documentés dans la littérature mais soit de magnitude inférieure aux coûts Dukascopy 1h, soit concentrés sur des fenêtres où le spread est trop élevé, soit sensibles au jour de la semaine (ven→lun) — aucun n'atteint le seuil après correction.

### Recommandation finale : **NO-GO**

- **Clôturer la piste OROCHI intraday 1h Dukascopy** : aucun mécanisme ne survit au protocole complet (net OOS, stress ×2, stabilité annuelle, FDR, DSR).
- **Ne pas ouvrir le hold-out 2022-01-01 → 2026-12-18** : il serait « brûlé » pour un signal dont la probabilité d'être réel est, après 543 tests, indistinguable du hasard.
- Ce qui pourrait être réactivé un jour (avec un nouveau protocole pré-enregistré, sans croiser avec les données déjà vues) : des données à fréquence/microstructure plus fines (carnet, tick, flux de fixing), les horizons mensuels (carry/momentum FX), ou un univers disposant de coûts plus faibles.

---

## Reproductibilité

```
.venv/Scripts/python.exe v3/gate4/g4_assainissement.py   # 4.0 (réconciliation + EUR asym sign-flip)
.venv/Scripts/python.exe v3/gate4/g4_spillover.py        # 4.1 (fenêtres & proxies)
.venv/Scripts/python.exe v3/gate4/candidates.py          # tables d'événements (data/v3/gate4_events.parquet)
.venv/Scripts/python.exe v3/gate4/g4_walkforward.py      # 4.2 (WF purgé + régimes causaux)
.venv/Scripts/python.exe v3/gate4/g4_models.py           # 4.3 (M0–M3)
.venv/Scripts/python.exe v3/gate4/g4_verdict.py          # 4.4 (N, BH, DSR, critères)
.venv/Scripts/python.exe v3/gate4/g4_consolidate.py      # gate4_results.json (fusionné)
.venv/Scripts/python.exe -m pytest tests/test_v3_gates.py -q
```

## Fichiers

- Code : `v3/gate4/{g4_assainissement,g4_spillover,candidates,g4_walkforward,g4_models,g4_verdict,g4_consolidate}.py`
- JSON : `reports/v3/gate4_results.json` (fusionné) + `gate4_assainissement.json`, `gate4_spillover.json`, `gate4_walkforward.json`, `gate4_models.json`, `gate4_verdict.json`
- Labels/événements : `data/v3/labels_asym_eur_signflip.parquet`, `data/v3/gate4_events.parquet`, `data/v3/gate4_daily.parquet`
- Rapport Porte 1→3 corrigé : `reports/OROCHI_V3_GATES_1_3.md` (addendum stress ×2 +1,12 ; addendum alignement spillover 0,0738)

---

**Rappel** : le hold-out `2022-01-01 → 2026-12-18` est resté **strictement intact et n'a jamais été lu, chargé ni évalué** pendant toute cette passe ; le registre `registry/trials.jsonl` n'a pas été modifié (35 essais v2).
