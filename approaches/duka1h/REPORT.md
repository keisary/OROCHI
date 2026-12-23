# DUKA1H — Dukascopy intraday 1h (overnight / sessions / momentum) — Rapport d'évaluation
## Verdict : **NO-GO** (non concluant)

DEV **2015-01-01 → 2020-12-31 seulement** (hold-out 2021-01-01 → 2026-12-18 jamais lu ; le
panel 1h est tronqué à la lecture, testé). **n_trials = 162** = 139 cumul projet + **23 essais**
pré-enregistrés (`trials.jsonl`, chaîne SHA-256 vérifiée, enregistrés avant tout run net).
Candidat principal a priori **E05** (overnight long panier US, expo 0,5, turnover 1,0/j) :
**Sharpe net −0,037, t −0,11, DSR(162) 0,003, maxDD 0,238, ×2 −0,530, turnover 0,684** →
échoue Sharpe, t, DSR, ×2 et sous-périodes (1/3 positive). Aucun des 23 essais ne passe tous
les seuils ; le meilleur Sharpe net est la baseline **E01 buy&hold USA500 (0,536)**.
## Hypothèse (LIT.md)

- **H1 overnight drift** (Cliff-Cooper-Gulen 2008 ; Lou-Polk-Skouras 2019) : sur indices, la prime
  est dans le close 16:00 ET → open 09:00 ET, l'intraday est plat/négatif.
- **H2 intraday momentum / sessions** (Gao, Han, Li & Zhou 2018 ; Ranaldo 2009) : la 1re heure
  prédit la dernière ; effets d'ouverture Londres/NY sur FX.
- **H3 TSMOM intraday** (Moskowitz-Ooi-Pedersen 2012) et reversal 24 h ; **H4 cross-section**
  indices/FX hebdo ; **H5** gap de week-end FX, overnight XAUUSD.
## Protocole (pré-enregistré, `PREREGISTRATION.md`)

- **Données** : `duka_1h` DEV seule, 79 instruments présents (78 tradables ; XAGAUD exclu, pas
  de spread daily DEV), 42 549 heures, 2,37 M barres. Nettoyage : OHLC cohérent, range ≤ 50 %,
  saut ≤ 20 % (ré-ancrage après 3 rejets).
- **Coûts** : `spread_bps_i` = médiane DEV de `spread/close` (`duka_1d`) ; **coût/jambe =
  0,5·spread + 0,5 bp** ; stress **×2** ; pas de funding.
- **Moteur deux couches** (gap `open/close−1` + corps `close/open−1`) : l'overnight entre à la
  clôture et sort **à l'open** (Wg=1, Wi=0 sur la barre de sortie) → rendement = `open(t+1)/
  close(t)−1` exact (testé à 2e-4 sur 60 fenêtres). Sessions locales : US 09:00-16:00 ET,
  Berlin 09:00-18:00, Londres 08:00-17:00, Tokyo 09:00-16:00, HK 09:00-17:00, Sydney 10:00-17:00 ;
  séances complètes seulement (JPN 749, HKG 489 → poids intermittent).
- **Juge** : rendements agrégés par jour UTC sur **2 192 jours calendaires** (jours plats = 0,
  ≈ 0,83× vs jours de bourse seuls), Sharpe ×√252, t, DSR(162), maxDD, turnover = moyenne de
  Σ|Δw|/jour, ×2, sous-périodes 2015-16 / 2017-18 / 2019-20. Baselines E01 buy&hold USA500,
  E02 TSMOM 12 m 14 indices, E03 TSMOM 12 m 78 instr. Nested WF E11 : train 252 / test 63 /
  embargo 0, choix Sharpe train parmi {E04,E05,E06,E09}. Vol targeting E10 : EWMA 0,94, cible
  10 %, cap 2×, causal.
## Chiffres (DEV, net sauf mention ; 2 192 jours ; DSR avec n_trials = 162)

| id | config | Sharpe | t | DSR | maxDD | Sh×2 | turn/j | Sh brut |
|---|---|---|---|---|---|---|---|---|
| E01 | buy&hold USA500 (baseline) | **0,536** | 1,58 | 0,134 | 0,348 | 0,536 | 0,000 | 0,536 |
| E02 | TSMOM 12 m 14 indices (baseline) | −0,137 | −0,40 | 0,001 | 0,312 | −0,158 | 0,039 | −0,116 |
| E03 | TSMOM 12 m 78 instr. (baseline) | −0,310 | −0,91 | 0,000 | 0,212 | −0,420 | 0,048 | −0,199 |
| **E05** | **overnight US expo 0,5 (candidat)** | **−0,037** | −0,11 | 0,003 | 0,238 | −0,530 | 0,684 | 0,455 |
| E04 | overnight US expo 1,0 | −0,037 | −0,11 | 0,003 | 0,429 | −0,530 | 1,368 | 0,455 |
| E06 | overnight 14 indices expo 0,5 | −0,779 | −2,30 | 0,000 | 0,463 | −2,126 | 1,551 | 0,571 |
| E07 | overnight long + intraday short US | −0,591 | −1,74 | 0,000 | 0,730 | −1,281 | 2,734 | 0,101 |
| E08 | overnight cond. intraday(t)<0, expo 0,5 | −0,002 | −0,01 | 0,003 | 0,149 | −0,353 | 0,420 | 0,348 |
| E09 | overnight + filtre SMA200, expo 0,5 | 0,176 | 0,52 | 0,015 | 0,126 | −0,402 | 0,538 | 0,752 |
| E10 | overnight 14 idx + vol target 10 % | −1,162 | −3,43 | 0,000 | 0,638 | −2,956 | 2,797 | 0,654 |
| E11 | nested WF {E04,E05,E06,E09} | −0,190 | −0,53 | 0,001 | 0,370 | −0,349 | 1,018 | — |
| E12 | Gao 1h long/short US | −1,245 | −3,67 | 0,000 | 0,452 | −2,405 | 1,366 | −0,075 |
| E13 | Gao 1h long-only US | −1,230 | −3,63 | 0,000 | 0,386 | −2,088 | 0,943 | −0,359 |
| E14 | momentum ouverture Londres FX (10 majeurs) | −1,304 | −3,84 | 0,000 | 0,309 | −2,679 | 1,422 | 0,084 |
| E15 | momentum ouverture NY FX (10 majeurs) | −1,537 | −4,53 | 0,000 | 0,277 | −3,187 | 1,420 | 0,134 |
| E16 | TSMOM FX 24 h (47 paires) | −1,729 | −5,10 | 0,000 | 0,353 | −3,527 | 0,918 | 0,185 |
| E17 | TSMOM FX 120 h | −0,619 | −1,82 | 0,000 | 0,176 | −1,314 | 0,367 | 0,090 |
| E18 | TSMOM indices 120 h | −0,189 | −0,56 | 0,001 | 0,365 | −0,367 | 0,365 | −0,008 |
| E19 | reversal FX 24 h | −2,178 | −6,42 | 0,000 | 0,405 | −4,202 | 0,918 | −0,185 |
| E20 | XSMOM indices 5 j hebdo | −0,827 | −2,44 | 0,000 | 0,590 | −1,122 | 0,541 | −0,530 |
| E21 | XSMOM FX 21 j hebdo | −0,401 | −1,18 | 0,000 | 0,389 | −0,563 | 0,270 | −0,239 |
| E22 | short gap week-end FX majeurs | −0,782 | −2,31 | 0,000 | 0,045 | −2,408 | 0,285 | 1,007 |
| E23 | overnight XAUUSD | 0,043 | 0,13 | 0,005 | 0,235 | −0,643 | 1,367 | 0,729 |

Dispersion des 4 variantes overnight US (E04/E05/E08/E09) : Sharpe net **−0,037 à 0,176** ; des 3
TSMOM intraday (E16/E17/E18) : −1,729 à −0,189 ; des 2 Gao (E12/E13) : −1,245 à −1,230. Le seuil
DSR(162) exige, pour une série gaussienne, un Sharpe net ≈ **1,47** (T = 2 192) : le meilleur essai
non-baseline (0,176) en est à 1,3 ; E01 lui-même n'atteint pas 0,8.
## Décomposition brute overnight / intraday (sans coûts, fenêtres de séance)

| instrument | séances | overnight %/an | Sharpe | intraday %/an | Sharpe | spread bps | coût AR %/an |
|---|---|---|---|---|---|---|---|
| USA500 | 1 497 | 6,1 | 0,48 | 5,6 | 0,43 | 2,29 | 8,3 |
| USA30 | 1 496 | 7,2 | 0,54 | 3,6 | 0,27 | 1,47 | 6,2 |
| USATECH | 1 497 | 12,0 | 0,88 | 8,8 | 0,55 | 2,67 | 9,3 |
| USSC2000 | 592 | 14,4 | 0,69 | −3,4 | −0,16 | 2,55 | 9,0 |
| DEU | 1 532 | 11,8 | 0,90 | −4,4 | −0,28 | 4,77 | 14,5 |
| GBR | 1 519 | 7,2 | 0,64 | −5,9 | −0,46 | 5,36 | 16,0 |
| ESP | 1 512 | 12,1 | 0,90 | −13,9 | −0,88 | 7,57 | 21,6 |
| HKG | 489 | 18,7 | 0,91 | −5,0 | −0,32 | 3,97 | 12,5 |
| XAUUSD | 1 499 | 9,3 | 0,92 | −0,3 | −0,03 | 2,51 | 8,8 |

L'effet overnight est **massif et conforme à la littérature** (6-19 %/an bruts, Sharpe 0,43-0,92,
intraday négatif sur 8 des 14 indices). Autres mesures brutes : corr 1re heure → dernière heure
≈ −0,09 (USA500), −0,06 (USATECH), 0,00 (DEU) → **pas de momentum intraday à la Gao en 1h** ;
corr(passé k h, 1 h suivante) ≈ |0,01| (k = 1-120 h, FX) ; autocorr overnight −0,10 à −0,17 ;
corr(intraday t, overnight t+1) = −0,15 (USA500).
## Ablations

- **Exposition** : E04 (expo 1,0) et E05 (expo 0,5) ont le **même Sharpe** (−0,037 ; la mise à
  l'échelle est linéaire) ; le turnover passe de 1,368 à 0,684/j → le plafond 1,0/j se respecte
  en halvant l'exposition, sans gagner de Sharpe.
- **Jambe intraday short** (E07 vs E04) : turnover 2,73/j, coûts 11,0 %/an, brut 0,101 vs 0,455
  → détruit la valeur. **Conditionnel intraday(t)<0** (E08) : −0,002 ; 3,9 bps/nuit tradée contre
  3,3 bps d'aller-retour ; brut 0,348.
- **Filtre SMA200** (E09 vs E05) : meilleur variant (brut 0,752, net 0,176, maxDD 0,126, 2/3
  sous-périodes positives, turnover 0,538) ; le filtre évite 2016 et 2018 mais le gain net
  (0,6 %/an) reste dans le bruit (t 0,52).
- **Vol targeting 10 %** (E10) : vol réalisée ~5-6 % → k ≈ 1,8 (cap 2) → turnover 2,80/j,
  coûts 15,9 %/an → −1,162. **Panier 14 indices** (E06) : coûts 8,8 %/an (DEU/GBR/ESP
  4,8-7,6 bps) → −0,779. **Nested WF** (E11) : 34 folds, choix E04 (15), E09 (14), E06 (2),
  OOS −0,190 → le tuning ne crée pas de signal.
- **XSMOM / TSMOM** bruts ≈ 0 ou négatifs (E16 +0,185, E17 +0,090, E18 −0,008, E20 −0,530, E21 −0,239) ;
  **gap week-end** (E22) : brut Sharpe 1,007 mais 0,4 %/an brut contre 0,7 %/an de coûts → −0,782.
## Pourquoi ça échoue

1. **Arithmétique des coûts** : un aller-retour quotidien coûte 2 × (0,5·spread + 0,5 bp)/jour =
   6,2 %/an (USA30) à 21,6 %/an (ESP) à expo 1,0 ; la prime overnight brute est du même ordre
   (6,1-18,7 %/an). Pour E05 : brut 1,01 bps/j vs coût 1,09 bps/j (turnover 0,684 × 1,59 bps) ;
   `breakeven_cost_mult` = **0,92** → il faudrait ~8 % de coûts en moins pour zéro, et bien moins
   pour un Sharpe ≥ 0,8 (spread médian ≈ 1,94 bps au lieu de 2,3 pour USA500). E09 : point mort
   1,30× mais 0,6 %/an seulement.
2. **Turnover** : l'overnight est un aller-retour par jour (2,0/j à expo 1,0) ; le plafond 1,0/j
   impose expo ≤ 0,5 (Sharpe inchangé, rendement absolu divisé par deux, coûts proportionnels).
3. **Verrou DSR** : à n_trials = 162 et T = 2 192, DSR ≥ 0,95 exige un Sharpe net ≈ 1,47 ; le
   meilleur essai (E09, 0,176) et E01 (0,536) en sont loin ; à coûts ×2, E05 = −0,530 et aucun
   essai n'est positif.
4. **Pas de signal intraday** : Gao 1h, sessions FX, TSMOM 1-120 h et cross-section sont bruts ≈ 0
   ou négatifs sur 2015-2020 ; le seul phénomène robuste est l'overnight des indices.
## 3 raisons de ne pas croire ce résultat (dans un sens comme dans l'autre)

1. **Le proxy de spread est grossier** : médiane *diurne* de `duka_1d` (2,3 bps pour USA500) et
   2 jambes/jour ; un courtier CFD/futures à 0,5-1 bp rendrait l'overnight net positif, mais le
   vrai spread à 16:00 ET et 09:00 ET est plus large que la médiane (biais inverse). Le chiffre
   à retenir est le point mort : spread ≈ 1,94 bps (USA500-like).
2. **L'implémentation 1h est grossière** : sortie « à l'open » via la barre 09:00-10:00 ET, gap
   mesuré open/close sur prix bid Dukascopy ; le « premier/dernier demi-heure » de Gao n'est pas
   isolable ; la plage de cotation des indices change (15 h/j jusqu'en 2018, 23 h/j en 2019-20) et
   les jours manquants (JPN, HKG, ITA, USSC2000 dès 2019) rendent les paniers hétérogènes.
3. **DEV = 6 ans (2015-2020)** : l'overnight 2015-2016 est quasi nul (USA500 +2,1 puis −0,9 %/an),
   le résultat est porté par 2017-2020 (8,8-11,3 %/an) ; le hold-out 2021-2026 (non lu) peut
   différer. 23 essais pré-enregistrés protègent du HARKing sur les essais, pas sur les choix de
   définition (sessions, heures d'ancre) faits après audit.
## Ce qu'on garde pour le composite / la suite

- **Décomposition overnight/intraday** par instrument (`reports/DUKA1H.json` →
  `diagnostics.decomposition`) : seul signal brut solide (Sharpe 0,43-0,92 sur indices).
- **Filtre SMA200 sur l'overnight** (E09) : meilleur compromis net (0,176, maxDD 0,126, 2/3
  sous-périodes) → brique de timing pour un composite, à condition de réduire les coûts.
- **Reversal conditionnel** (corr intraday t → overnight t+1 = −0,15) et **gap week-end** des
  majeurs FX (brut Sharpe 1,0, rendement brut minuscule) : signaux à coût quasi nul mais trop
  faibles seuls.
- **Hold-out 2021-2026 intact** ; pas de v1 DUKA1H.
## Repro

- `"$PY" -m approaches.duka1h.run --out reports/DUKA1H.json` (~28 s) → `reports/DUKA1H.json`, `reports/DUKA1H.md`.
- `"$PY" -m pytest approaches/duka1h/tests -q` → **18 tests verts** (dont 4 no-lookahead : perturbation
  des prix futurs → poids passés inchangés ; `daily_close` ne lit rien après l'ancre ; Gao n'utilise
  que la 1re heure). `src/` : config, data, sessions, costs, weights, risk, evaluate, diagnostics,
  experiments ; `preregister_all.py` (23 essais, chaîne valide).
