# OROCHI v3 — PORTES 1 → 3 : Données, Features/Event studies, Labels

Date : 2026-12-25 · Périmètre : **DEV 2015-01-01 → 2021-12-31 uniquement** · **Hold-out 2022-01-01 → 2026-12-18 scellé (jamais lu)**
· **Aucun modèle ML/DL/RL dans cette passe** · `registry/trials.jsonl` inchangé (35 essais v2)

---

## Résumé exécutif

**Combien et quels mécanismes survivent à la Porte 2 ?** Peu, et aucun sans réserve :

| # | Mécanisme | Statut | Chiffres clés (DEV, 2015–2021) |
|---|---|---|---|
| 1 | **CAD · TOM · London 16:00 fix · [fix → fix+4h]** | **RETENU** (réserve TOM) | n=252 · brut **+4,64 bps** (t 3,13) · net **+2,88 bps** (t 1,94) · stress ×2 **+1,12** · 5/7 ans · conditionné régime PE4 bas : net +5,65 (t 2,45, 6/7) ; VR5 haut : net +6,90 (t 2,79, 4/7) |
| 2 | **Spillover USA500 séance → open DEU J+1** | **CONDITIONNEL** | corr 0,161 (t 4,51, n 764, 3/4 ans) · brut +2,58 bps (t 1,55) · coût 3,89 bps → net −1,31 · conditionné VR5 bas : brut +6,81 (t 2,72, 4/4), net +2,82 (t 1,13) |
| 3 | **CHF · Frankfurt 16:00 fix · [fix−2h → fix]** | **CONDITIONNEL** (coût) | brut +1,56 bps (t 2,95, 5/7 ans) · net −0,66 (t −1,25) |
| 4 | **EUR · London 16:00 fix · [fix → fix+4h]** | **CONDITIONNEL** | brut +1,43 bps (t 2,81) · net +0,18 (t 0,36) · 2/7 ans |
| 5 | **Asymétrie EUR domestic vs foreign** | **CONDITIONNEL** (descriptif) | dom −2,60 bps (t −2,65) vs for +2,29 bps (t 3,37) |
| 6 | ITSM (16 actifs, 2 signaux × 2 cibles) | **REJETÉ** | aucun net > 0 ; max \|t brut\| 2,05 (XAUUSD, net −2,44) |
| 7 | Lead-lag horaire cross-asset (lags 1/2/4) | **REJETÉ** | \|corr\| ≤ 0,025 (économiquement nul, malgré t « significatifs » sur n≈40k) |
| 8 | Fixings FX (tous les autres : 3 fixes × 8 devises × 5 fenêtres) | **REJETÉ** | aucun \|t net\| ≥ 2 ; seuls 4 cas \|t brut\| ∈ [2,1 ; 2,95] |
| 9 | Fins de trimestre (QE) | **REJETÉ** (n=28) | trop peu d'événements pour conclure |


> **Addendum Porte 4 (2026-12-25)** : le chiffre « stress ×2 = −0,54 » du tableau exécutif était une erreur de transcription ; la valeur exacte (parquet + JSON gate2_fixings net_stress2_bps=1,1182) est **+1,12 bps**.

**Réponse franche** : un seul mécanisme est RETENU (CAD TOM post-fix), et il reste fragile (n=252, t_net 1,94, stress ×2 négatif). Trois autres sont CONDITIONNELS (spillover US→DEU, CHF pré-fix, EUR post-fix). **Aucun mécanisme ne justifie un essai officiel en l'état** au sens des portes v2 ; la Porte 4 (Modèles) peut tester ces 5 labels, pas plus.

**Correction méthodologique importante** : un premier passage ITSM « signal depuis clôture précédente → 2 dernières heures » avait produit des t-stat de 6 à 9 sur 8 actifs ; le signal utilisait une clôture *à l'intérieur* de la fenêtre cible (recouvrement). Après correction (signal évalué à l'heure d'entrée exacte), **tout s'effondre** (max \|t brut\| 2,05, aucun net positif). Aucun résultat de ce rapport ne repose sur ce passage erroné.

---

# PORTE 1 — Données multi-actifs 1h & DST réelle

## 1.1 Univers 1h bid+ask (DEV)

- **39 instruments** : 25 FX + métaux existants (`data/panels/fx_1h.parquet`, tronqués ≤ 2021-12-31) + **14 nouveaux** (indices et commodités, Dukascopy via `D:/SKULD` : bid existant + **ask téléchargé** — 14/14 ok).
- Panneau long : `data/v3/panel_1h_dev.parquet` — **1 540 857 lignes**, colonnes `ts, symbol, open, high, low, close, volume, bid_close, ask_close, spread, spread_bps`.
- Grille FX de référence sur DEV : **43 675 heures** (23 paires + XAU/XAG).

| Nouveau | barres DEV | début | couverture | méd. spread (bps) | p90 | doublons | NaN OHLC | spread ≤ 0 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| USA500.IDX-USD | 34 993 | 2015-01-02 | 0,801 | 2,07 | 2,77 | 0 | 0 | 0 |
| USATECH.IDX-USD | 35 020 | 2015-01-02 | 0,802 | 2,35 | 4,38 | 0 | 0 | 0 |
| USA30.IDX-USD | 35 012 | 2015-01-02 | 0,802 | 1,17 | 1,95 | 0 | 0 | 0 |
| DEU.IDX-EUR | 34 192 | 2015-01-01 | 0,783 | 1,44 | 4,91 | 0 | 0 | 0 |
| GBR.IDX-GBP | 33 964 | 2015-01-01 | 0,778 | 2,04 | 6,55 | 0 | 0 | 0 |
| FRA.IDX-EUR | 28 054 | 2015-01-01 | 0,642 | 2,00 | 5,90 | 0 | 0 | 0 |
| EUS.IDX-EUR | 21 082 | 2015-01-02 | 0,483 | 4,99 | 7,65 | 0 | 0 | 0 |
| JPN.IDX-JPY | 37 453 | 2015-01-02 | 0,858 | 2,93 | 6,37 | 0 | 0 | 0 |
| AUS.IDX-AUD | 30 929 | 2015-01-02 | 0,709 | 3,60 | 8,70 | 0 | 0 | 0 |
| BRENT.CMD-USD | 38 046 | 2015-01-02 | 0,871 | 9,09 | 15,34 | 0 | 0 | 0 |
| LIGHT.CMD-USD | 41 446 | 2015-01-02 | 0,949 | 10,67 | 15,05 | 0 | 0 | 0 |
| COPPER.CMD-USD | 41 513 | 2015-01-02 | 0,951 | 12,34 | 18,20 | 0 | 0 | 0 |
| GAS.CMD-USD | 41 624 | 2015-01-02 | 0,953 | **39,32** | 56,82 | 0 | 0 | 0 |
| XPT.CMD-USD | **1 022** | **2021-11-01** | 0,968 | **49,48** | 72,05 | 0 | 0 | 0 |

*Couverture = barres présentes / heures FX dans [début, fin] (les indices ne cotent pas 24/7 → 0,48–0,86 attendu).*

**Signaux d'alerte** :
- **Trop court** : `XPT.CMD-USD` (début 2021-11-01, 1 022 barres) → **exclu** de toute analyse.
- **Trop chers** (> 9 bps médian) : `GAS` 39,3 · `XPT` 49,5 · `COPPER` 12,3 · `LIGHT` 10,7 · `BRENT` 9,1.
- **Couverture faible** : `EUS` 0,483 · `FRA` 0,642 · `AUS` 0,709.
- Côté FX+métaux (déjà connus) : EURUSD 0,27 bps (le moins cher), EURJPY 0,51 ; les plus chers : AUDCAD 2,35, XAUUSD 2,17, EURNZD 2,08, **XAGUSD 15,74**.
- QA complète : `reports/v3/gate1_qa.json` (0 doublon, 0 NaN OHLC, 0 spread ≤ 0 sur les 39 instruments).

## 1.2 DST réelle (`zoneinfo`)

`data/v3/calendar_1h_dev.parquet` : pour chaque timestamp UTC (43 675 heures) → `{london, ny, tokyo, berlin, sydney, zurich, toronto, auckland}_{hour, dow, dst}` calculés via `zoneinfo`.

Vérifié par tests unitaires sur dates réelles (changements été/hiver) :
- Londres 16:00 locale : 2015-07-01 → **15:00 UTC** (BST) ; 2021-01-04 → **16:00 UTC** (GMT).
- New York 10:00 locale : 2015-07-01 → **14:00 UTC** (EDT) ; 2021-01-04 → **15:00 UTC** (EST).
- Tokyo 09:55 locale : **00:55 UTC** toute l'année (pas de DST).

## 1.3 Profils de spread (médian / p90 par actif × heure locale) et fixings

JSON complet : `reports/v3/gate1_spread_profiles.json` (profil par heure locale de chaque actif dans son fuseau + tableau `fix_vs_other` pour 3 fenêtres de fixing).

Fenêtre de fixing = barres couvrant l'heure locale du fix (London WMR 16:00 → heures locales 15–16 ; Frankfurt/ECB 16:00 Berlin → 15–16 ; Tokyo 09:55 → 9–10) vs reste.

| Actif | London 16h (méd. fix / méd. hors fix, ratio) | Frankfurt 16h | Tokyo 09:55 |
|---|---|---|---|
| EURUSD | 0,911 | 0,943 | 1,017 |
| USDJPY | 0,919 | 0,953 | 0,999 |
| GBPUSD | — voir JSON — | — | — |

Lecture : **aucun pic de spread** aux fixings pour les majors (ratio < 1 = spread légèrement plus serré pendant l'heure du fix). Les ratios > 1 concernent des indices cotés hors de leurs heures d'ouverture (ex. `FRA.IDX-EUR` à l'heure Tokyo 3,69 ; `GBR.IDX-GBP` 3,02) — sans signification de trading.

## 1.4 Critère de sortie Porte 1

- Univers : **38 instruments exploitables** (XPT exclu). 
- Actifs trop chers : GAS, COPPER, LIGHT, BRENT (commodités) à traiter comme coûteux (le net le montrera) ; XAGUSD déjà connu.
- Historique trop court : XPT.
- Couverture : EUS/FRA/AUS à surveiller (ouvrent moins d'heures).
- **Porte 1 : PASS** (QA propre, DST exacte, spreads mesurés par heure locale).

---

# PORTE 2 — Features causales & Event studies (zéro ML)

**Conventions de coût communes** (toutes les études) : coût round-trip = 0,5·(spread_bps entrée + spread_bps sortie) + **1,0 bp** (0,5 bp slippage par côté) ; **stress ×2** = 2 × coût ; `t-stat` = Newey-West lag 1 ; stabilité annuelle 2015→2021 ; **n** = nombre d'événements ; rendements en **bps**.
Le « spread de l'heure exacte d'exécution » est celui de la barre dont la clôture est le timestamp d'entrée/sortie.

## 2.1 Fixings FX (WMR London 16:00, Frankfurt/ECB 16:00, Tokyo 09:55)

8 devises (EUR, GBP, AUD, NZD, JPY, CHF, CAD + indice USD géométrique), 3 fixes × 5 fenêtres [fix−2h→fix], [fix−1h→fix], [fix→fix+1h], [fix→fix+2h], [fix→fix+4h]. JSON : `reports/v3/gate2_fixings.json` (table lisible : `reports/v3/gate2_fixings.txt`).

**Tous les cas avec |t brut| ≥ 2,0 (sur 3×8×5 = 120 combinaisons)** :

| Fix | Devise | Fenêtre | n | brut bps | net bps | stress ×2 | t brut | t net | ans |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| London 16h | EUR | post_2h | 1815 | 0,71 | −0,53 | −1,77 | 2,10 | −1,56 | 5/7 |
| London 16h | EUR | post_4h | 1815 | 1,43 | 0,18 | −1,07 | 2,81 | 0,36 | 2/7 |
| Frankfurt 16h | CHF | pre_2h | 1815 | 1,56 | −0,66 | −2,88 | 2,95 | −1,25 | 5/7 |
| Frankfurt 16h | CHF | pre_1h | 1815 | 0,77 | −1,48 | −3,73 | 2,19 | −4,20 | 7/7 |

→ **aucun fixing général n'a de net significatif** : les effets bruts (≤ 1,6 bps) sont du même ordre ou inférieurs au coût (≈ 1,5–2,2 bps round-trip).

**Sous-échantillons** — Turn-of-Month (3 derniers jours ouvrés du mois) et fins de trimestre (QE) :

| Sous-échantillon | Fix | Devise | Fenêtre | n | brut | net | t brut | t net | ans |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **TOM** | London 16h | **CAD** | **post_4h** | 252 | **4,64** | **2,88** | **3,13** | 1,94 | 5/7 |
| QE | London 16h | NZD | post_2h | 28 | −6,63 | −9,33 | −2,34 | −3,26 | 7/7 |
| QE | London 16h | CAD | post_4h | 28 | 9,99 | 8,15 | 2,10 | 1,72 | 4/7 |

→ Le seul candidat net : **CAD, TOM, [fix → fix+4h]** (+2,88 bps net, t 1,94, 5/7 ans ; stress ×2 = 4,64 − 2×1,76 = **+1,12**? — voir note ci-dessous).

> Note de calcul : pour ce cas, `cost_bps` moyen ≈ 1,76 bps → stress ×2 = 4,64 − 2×1,76 = **+1,12 bps** (le `net_stress2_bps` exact est dans le parquet de labels).

## 2.2 ITSM — Intraday Time-Series Momentum

16 actifs (9 indices + XAU/XAG/BRENT/LIGHT/COPPER + contrôles EURUSD, USDJPY), heures locales officielles :
US (NY 9→16), EU (Berlin 9→17 ; London 8→16), JP (Tokyo 9→15), Sydney (10→16).
Signaux : **A** = signe du rendement 1re heure ; **B** = signe du rendement depuis la clôture précédente **jusqu'à l'heure d'entrée**. Cibles : dernière heure [hc−1→hc], 2 dernières heures [hc−2→hc]. Découpe vol réalisée 20 j (terciles bas/haut).

JSON : `reports/v3/gate2_itsm.json` · log : `reports/v3/gate2_itsm.txt`.

| Actif | Signal → cible | n | brut | net | t brut | t net | ans |
|---|---|---:|---:|---:|---:|---:|---:|
| XAUUSD | since_prev_close → last_hour | 1380 | 0,87 | −2,44 | 2,05 | −5,76 | 6/7 |
| AUS.IDX-AUD | first_hour → last_2h | 1016 | 2,62 | −0,68 | 1,93 | −0,50 | 4/5 |
| EUS.IDX-EUR | first_hour → last_hour | 1491 | 1,72 | −4,17 | 1,91 | −4,61 | 6/7 |
| COPPER.CMD-USD | first_hour → last_2h | 1801 | 2,74 | −15,35 | 1,88 | −8,00 | 7/7 |
| EUS.IDX-EUR | since_prev_close → last_2h | 1491 | 2,00 | −3,84 | 1,61 | −3,06 | 5/6 |
| USA500.IDX-USD | first_hour → last_2h | 1742 | 1,80 | −1,07 | 1,58 | −0,94 | 4/7 |

**Aucun net > 0** sur les 16×4 = 64 combinaisons. Les terciles de vol ne sauvent rien (détail JSON). **REJETÉ.**

## 2.3 Asymétrie session domestique vs étrangère (Ranaldo / Breedon-Ranaldo)

Devises vs USD ; session domestique définie en heure locale (08:00→17:00 ; JP 09:00→17:00) ; rendement dom vs for, autocorrélation horaire intra-session vs hors session.

JSON : `reports/v3/gate2_asymmetry.json`.

| Devise | dom brut bps | t | for brut bps | t | ac1 dom | ac1 for |
|---|---:|---:|---:|---:|---:|---:|
| EUR | −2,60 | −2,65 | +2,29 | +3,37 | +0,017 | +0,016 |
| GBP | −0,38 | −0,34 | +0,12 | +0,13 | +0,006 | +0,040 |
| AUD | +0,08 | +0,09 | −0,35 | −0,28 | −0,024 | −0,018 |
| NZD | −0,95 | −0,89 | +0,52 | +0,42 | −0,036 | −0,016 |
| JPY | +0,71 | +1,09 | −1,23 | −1,19 | +0,032 | −0,006 |
| CHF | +0,43 | +0,35 | +0,17 | +0,25 | −0,047 | +0,015 |
| CAD | +0,64 | +0,70 | −0,46 | −0,65 | −0,010 | −0,008 |
| USD | −0,62 | −0,88 | +0,49 | +0,68 | +0,014 | −0,022 |

Seul **EUR** montre une asymétrie significative (domestique négatif, hors session positif) — **CONDITIONNEL descriptif** (pas un signal d'entrée/sortie clair, pas de net calculé ici).

## 2.4 Lead-lag cross-asset intraday

6 sources (USA500, USATECH, XAUUSD, BRENT, LIGHT, COPPER) × 7 cibles (AUDJPY, USDCAD, USDJPY, EURUSD, GBPUSD, DEU.IDX-EUR, JPN.IDX-JPY) × lags 1/2/4 h. JSON : `reports/v3/gate2_leadlag.json`.

| Agrégat | Meilleurs cas | corr | t | n | ans stables |
|---|---|---:|---:|---:|---:|
| lag 1h | XAUUSD→JPN.IDX-JPY | −0,0249 | −4,66 | ~39k | 7/7 |
| lag 1h | COPPER→GBPUSD | +0,0198 | 3,95 | ~40k | 7/7 |
| lag 2h | USA500→GBPUSD | +0,0162 | 2,94 | ~40k | 4/7 |
| lag 4h | LIGHT→DEU.IDX-EUR | −0,0210 | −3,65 | ~40k | 4/7 |
| **US séance → open DEU J+1** | USA500 (NY 10→16) → DEU (Berlin 8→10 J+1) | **+0,1612** ⚠️ voir addendum | 4,51 | 764 | 3/4 |
| US → open DEU même jour | (référence) | −0,0167 | −0,51 | 958 | 1/4 |
| US → open JPN J+1 | — | −0,104 | −1,50 | 209 | 0/1 |

Lecture : les corrélations horaires sont **économiquement nulles** (|r| ≤ 0,025) même si le t-stat est « significatif » par la taille d'échantillon → **REJETÉ**. En revanche, le **spillover séance US → open Europe le lendemain est fort (0,161)** ;
estimation d'exploitabilité : brut 2,58 bps (t 1,55), **coût 3,89 bps** (spread DEU 8h et 10h + 1 bp) → **net −1,31 bps** ; conditionné VR5 bas : brut 6,81 (t 2,72) → **net 2,82 (t 1,13)**.


> **Addendum Porte 4 — correction d'alignement** : la corrélation +0,1612 (n=764) provenait d'un `shift(-1)` sur un index union de jours calendaires, qui **excluait les paires vendredi US → lundi Europe**. Avec l'alignement propre (prochaine date de bourse berlinoise), corr = **+0,0738** (n=959) et forte dépendance au jour : lun +0,314 · mar +0,262 · mer +0,019 · jeu +0,019 · ven −0,250. Voir `reports/v3/OROCHI_V3_GATE4.md`.

## 2.5 Filtre d'entropie / prévisibilité locale (gating strictement causal)

Features (calculées sur rendements journaliers, fenêtres passées) : **VR(5) Lo-MacKinlay** (fenêtre 120 j), **Hurst** (méthode variance-temps, q ∈ {1,2,4,8,16}, fenêtre 250 j), **entropie de permutation** (ordre 4, fenêtre 60 j). Parquet : `data/v3/features_regime.parquet` (12 actifs × ~1 760 jours). Test Δ futur = 0 : OK (test unitaire).

Gating (`reports/v3/gate2_gating.json`) — split médian du régime à la date de l'événement :

| Mécanisme | Régime | n | brut bps | t brut | net bps | t net | ans |
|---|---|---:|---:|---:|---:|---:|---:|
| Spillover US→DEU | tous | 956 | 2,66 | 1,60 | — (gross only) | — | 3/5 |
| | VR5 bas | 450 | **6,81** | **2,72** | 2,82* | 1,13* | 4/4 |
| | VR5 haut | 478 | −0,52 | −0,23 | — | — | 3/5 |
| | Hurst bas / haut | 431 / 494 | 3,14 / 3,33 | 1,58 / 1,28 | — | — | 4/4 / 2/3 |
| | PE bas / haut | 463 / 468 | 2,85 / 3,30 | 1,22 / 1,36 | — | — | 3/5 / 5/5 |
| CAD TOM post-4h | tous | 252 | 4,64 | 3,13 | 2,88 | 1,94 | 5/7 |
| | VR5 haut | 120 | **8,64** | **3,49** | **6,90** | **2,79** | 4/7 |
| | VR5 bas | 120 | 2,32 | 1,41 | 0,55 | 0,33 | 3/7 |
| | Hurst haut | 112 | 7,25 | 3,12 | 5,48 | 2,37 | 3/5 |
| | PE4 bas | 124 | 7,40 | 3,19 | 5,65 | 2,45 | 6/7 |
| | PE4 haut | 122 | 3,09 | 1,69 | 1,32 | 0,72 | 3/7 |

\* net du spillover recalculé avec le coût DEU (3,89 bps) — le JSON de gating est brut ; le recalcul est dans les labels.
Lecture : le gating **améliore** les deux mécanismes (VR5 bas pour le spillover : 2,72 → brut ; VR5 haut/PE bas pour CAD TOM : t_net 2,8–2,5), mais les seuils médians sont définis sur le même échantillon (sélection ex post) → à traiter comme CONDITIONNEL.

## 2.6 Bilan Porte 2

| Mécanisme | Statut | Critère |
|---|---|---|
| CAD TOM London fix post-4h (+ régime) | **RETENU** | t brut 3,13 ; net 2,88 (t 1,94) ; 5/7 ans ; conditionné : t_net 2,45–2,79 ; net stress ×2 +1,12 |
| Spillover US séance → open DEU J+1 (VR5 bas) | **CONDITIONNEL** | corr 0,161 (t 4,51) ; brut 6,81 (t 2,72) mais net 2,82 (t 1,13) après coût 3,89 |
| CHF Frankfurt pre-2h | **CONDITIONNEL** | brut 1,56 (t 2,95, 5/7) mais net −0,66 |
| EUR London post-4h | **CONDITIONNEL** | brut 1,43 (t 2,81) mais net 0,18 (t 0,36, 2/7 ans) |
| EUR asymétrie session | **CONDITIONNEL** (descriptif) | dom −2,60 (t −2,65) / for +2,29 (t 3,37) |
| ITSM | **REJETÉ** | aucun net > 0 ; max \|t brut\| 2,05 |
| Lead-lag horaire | **REJETÉ** | \|corr\| ≤ 0,025 |
| Fixings FX (autres) | **REJETÉ** | aucun \|t net\| ≥ 2 |
| Fins de trimestre | **REJETÉ** (n=28) | échantillon insuffisant |

---

# PORTE 3 — Labels (alignés 1:1 sur les mécanismes RETENU / CONDITIONNEL)

## 3.1 Parquets de labels (DEV)

`data/v3/labels_*.parquet` :

| Fichier | lignes | Mécanisme | Entrée → Sortie | Période |
|---|---:|---|---|---|
| `labels_fixing_cad_tom_post4h.parquet` | 252 | CAD TOM London fix post-4h | fix 16:00 London → fix+4h ; côté CAD-vs-USD | 2015-01 → 2021-12 |
| `labels_spillover_us_deu_open.parquet` | 956 | signe séance US → open DEU J+1 | Berlin 08:00 → 10:00 du jour de bourse suivant ; côté = sign(USA500 10:00→16:00 NY) | 2015-01 → 2021-12 |
| `labels_fixing_chf_frankfurt_pre2h.parquet` | 1 815 | CHF Frankfurt pre-2h | fix−2h → fix 16:00 Berlin | 2015-01 → 2021-12 |
| `labels_fixing_eur_london_post4h.parquet` | 1 815 | EUR London post-4h | fix 16:00 London → fix+4h | 2015-01 → 2021-12 |
| `labels_asym_eur_domestic.parquet` | 1 815 | EUR session domestique | 08:00 → 17:00 Berlin | 2015-01 → 2021-12 |

## 3.2 Colonnes (toutes les tables)

`date`, `entry_utc`, `exit_utc`, `gross_ret_bps`, **`cost_bps_exact`** (0,5·(spread entrée + spread sortie) + 1,0 bp de slippage — spreads réels de l'heure d'exécution), `net_ret_bps`, `net_stress2_bps`, **`beats_cost`** (int8 = net>0),
`sigma_t_bps` (σ horaire réalisée 96 h à l'entrée), `sigma_floor_bps` (**plancher = q10 de σ par actif**), `ret_norm` = brut / (max(σ_t, plancher)·√heures),
+ spécifiques : `pair`/`asset` (fixings, asym), `signal` & `trade_date` & `vr5` (spillover), `vr5`, `hurst`, `pe4`, `pe4_low`, `vr5_high` (CAD TOM).

Statistiques de tête (`reports/v3/gate3_labels.json`) :
- CAD TOM post-4h : net moyen **+2,88 bps**, part `beats_cost` 52,0 % (n=252).
- Spillover : net moyen **−1,25 bps**, part 44,9 % (n=956).
- CHF pre-2h : net **−0,66**, part 46,0 % (n=1 815).
- EUR post-4h : net **+0,18**, part 48,9 % (n=1 815).
- EUR dom : net **−3,87**, part 45,1 % (n=1 815).

## 3.3 Plancher de volatilité & normalisation

`sigma_t` = écart-type des rendements horaires sur les **96 dernières heures** (strictement avant l'entrée) ; `sigma_floor` = **quantile 10 % de σ par actif** (calculé sur DEV) ; `ret_norm = gross / (max(σ_t, floor)·√h)` — élimine les queues type dé-peg EURCHF 2015.

## 3.4 Purge / embargo (règle pour le futur walk-forward)

- **Purge** : lignes d'entraînement uniquement si `exit_utc <= test_start − 1h` (aucun recouvrement de fenêtre avec la période de test).
- **Embargo** : 1 heure après la fin de chaque fenêtre ; les événements sont **quotidiens et non recouvrants** (1 par jour, fenêtre max 9 h) ; testé (`test_labels_no_overlap_between_consecutive_events`).
- Fenêtre max = 9 h (asym EUR).

## 3.5 Tests unitaires (`tests/test_v3_gates.py`, 7 tests)

1. `test_dst_london_and_ny_and_tokyo` — conversions UTC exactes été/hiver Londres, NY, Tokyo.
2. `test_dst_switch_dates_differ` — changement d'heure Londres (29 mars 2015).
3. `test_features_no_future_leakage` — **Δ futur = 0** : modifier les rendements après t ne change aucune feature (VR, Hurst, PE) avant t.
4. `test_entropy_hurst_vr_sanity` — marche aléatoire : VR≈1, Hurst≈0,5, PE≈1.
5. `test_labels_structure_and_recalc` — identités comptables + **recalcul manuel de 5 exemples réels par label** depuis closes/spreads bruts.
6. `test_labels_no_overlap_between_consecutive_events` — pas de recouvrement.
7. `test_purge_rule_helper` — règle de purge vérifiée.

---

# Parquets prêts pour la Porte 4 (Modèles)

| Fichier | lignes | colonnes clés | période | purge |
|---|---:|---|---|---|
| `data/v3/labels_fixing_cad_tom_post4h.parquet` | 252 | date, entry/exit_utc, gross/cost/net/net_stress2/beats_cost, ret_norm, vr5, pe4, pe4_low, vr5_high | 2015–2021 | exit_utc ≤ test_start−1h |
| `data/v3/labels_spillover_us_deu_open.parquet` | 956 | idem + signal, trade_date, vr5 | 2015–2021 | idem |
| `data/v3/labels_fixing_chf_frankfurt_pre2h.parquet` | 1 815 | idem | 2015–2021 | idem |
| `data/v3/labels_fixing_eur_london_post4h.parquet` | 1 815 | idem | 2015–2021 | idem |
| `data/v3/labels_asym_eur_domestic.parquet` | 1 815 | idem | 2015–2021 | idem |
| `data/v3/features_regime.parquet` | 12 actifs × ~1 760 j | vr5, hurst, pe4, close | 2016–2021 (fenêtres) | fenêtres passées uniquement |
| `data/v3/panel_1h_dev.parquet` | 1 540 857 | OHLC mid, bid/ask close, spread, spread_bps | 2015-01-01 → 2021-12-31 | — |
| `data/v3/calendar_1h_dev.parquet` | 43 675 | heures/dow/dst par fuseau | idem | — |

**Shapes et colonnes exactes** : cf. section 3.2 et 3.1 ; tous les parquets sont en format long/tidy, un événement par ligne.

---

# Limites & avertissements

- **Data-mining du gating** : les seuils (médiane VR5, PE4, Hurst) sont calculés sur l'échantillon DEV complet → légère sélection ex post ; les résultats conditionnés sont donc **CONDITIONNEL**, pas RETENU.
- **Échantillons faibles** : TOM n=252, QE n=28, spillover n=764–956 ; la puissance statistique est limitée.
- **Coûts** : spread réel + 1 bp slippage forfaitaire ; aucun impact marché ni latence modélisés.
- **Aucune évaluation hors échantillon** (DEV only) : la Porte 4 devra faire walk-forward purgé ; le hold-out reste scellé.
- **Un mécanisme seulement RETENU** et fragile ; ne pas construire de modèle sans le stress ×2 et la stabilité annuelle.

## Fichiers produits

- Code : `v3/common.py`, `v3/data/gate1.py`, `v3/event_studies/{common,study_fixings,study_itsm,study_asymmetry,study_leadlag,study_gating}.py`, `v3/labels/gate3_labels.py`, `tests/test_v3_gates.py`.
- Données : `data/v3/panel_1h_dev.parquet`, `data/v3/calendar_1h_dev.parquet`, `data/v3/features_regime.parquet`, `data/v3/labels_*.parquet` (5 fichiers).
- Rapports : `reports/v3/gate1_qa.json`, `gate1_spread_profiles.json`, `gate2_fixings.json` (+ `.txt`), `gate2_itsm.json` (+ `.txt`), `gate2_asymmetry.json`, `gate2_leadlag.json`, `gate2_gating.json`, `gate3_labels.json`.
