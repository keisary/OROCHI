# Système composite OROCHI (regime + gating/MoE + overlay de risque)

**Verdict : NO-GO au sens littéral d'OBJECTIVE v2** (DSR ≥ 0.95 sur `n_trials` TOTAL cumulé :
47 v0 + 36 SYS = 83 → **0.909**). Le meilleur candidat pré-enregistré, **SYS-E32**
(statique momentum 0.20 / carry 0.80 + overlay de risque), passe **tous les autres seuils**,
y compris DSR 0.951 sur les 36 essais SYS seuls : Sharpe net OOS **1.584**, t **3.79**,
DSR **0.951** (cumulé 0.909), maxDD **0.201**, Sharpe ×2 **1.433**, turnover **0.110/j**,
3/3 sous-périodes positives. `n_trials = 36` (chaîne SHA-256 valide), DEV ≤ 2026-05-31,
hold-out 2026-06-01 → 2026-12-21 jamais lu.

## Hypothèse
H1 : un système dollar-neutre multi-experts (momentum, carry, reversal, méta-filtre A4),
routé par un détecteur de régime causal (HMM 2 états ou seuils vol×tendance), avec un
overlay de risque (vol target 25 %, throttle de drawdown 8/16 %, plafond |w_i|, lissage)
ramène le maxDD sous 0.25 et tient Sharpe ≥ 0.8 à coûts ×2 — les deux portes qui tuaient
toutes les approches v0 (maxDD 0.45–0.73 ; ×2 ≤ 0.78).

## Protocole (juge COMMON inchangé)
- Données `PanelStore("D:/OROCHI/data")` → `crypto_1d` + `funding_1d`, tronquées ≤ 2026-05-31
  (2458 dates, 500 symboles ; 44.3 noms éligibles/jour).
- Univers top 50 par `quote_volume` médian 30 j, historique ≥ 30 j (règle S0 reproduite).
- Coûts taker 5 bps + slippage 1 bp sur le turnover, funding journalier ; stress ×2.
- Walk-forward purgé train 365 / test 90 / embargo 7 → OOS = 2086 j (2020-09-14 → 2026-05-31).
- Métriques `socle.backtest.metrics.summarize_metrics` ; DSR avec n = 36 (SYS) et n = 83 (cumulé 47 v0 + 36).
- 36 essais **pré-enregistrés avant évaluation** dans `trials.jsonl` (3 batches), configs
  complètes rejouées par `run.py`. Aucun paramètre choisi sur le test sans nouvel essai compté.
- Reproduction exacte du pipeline : tsmom_30 0.7405 / DD 0.491 ; carry A2-E08 1.0679 / DD 0.520 ;
  meta A4-E01 0.9962 / DD 0.725 ; reversal −0.1591 — identiques à S0/A2/A4.

## Architecture (`src/`)
- **Experts** (causaux, dollar-neutres, Σ|w|=1 sur l'univers éligible) : momentum = signe
  ret30 (≡ tsmom_30) ; carry = funding 7 j lag 1, quintiles 20 % (≡ A2-E08) ; reversal =
  −signe ret5 ; meta = LightGBM A4 (11 features, triple-barrière H=14 k=1.5, p>0.55, walk-forward
  purgé, réutilise `approaches/a4_filtre/src`).
- **Détecteur de régime** (`regime.py`) : observation [ret moyen equal-weight, log vol 20 j
  annualisée]. (a) HMM gaussien 2 états, EM maison, **fit sur le train seul** par fold,
  probas par **filtrage forward** (pas de Viterbi/smoothing) ; (b) seuils : vol 20 j vs médiane
  roulante 365 j × tendance (somme 20 j) → 4 états. HMM OOS : états 53/47 %, dwelling ~41 j,
  switch 3.4 %/j, A diag moyen 0.977/0.974, corr(p_high, vol courante) 0.62, vol future 0.19.
- **Gating / H-MoE** (`gating.py`) : par fold, allocation d'état = parties positives des Sharpes
  journaliers nets des experts sur le train de l'état (argmax des probas train), état < 20 j →
  pooled, shrinkage 0.3 vers pooled, cash autorisé si aucun Sharpe > 0. Appliqué aux poids par actif.
- **Overlay** (`overlay.py`) : k_vol = min(1, 25 % / vol réalisée 30 j décalée 1 j), throttle DD
  k_dd = clip((0.16−DD)/(0.16−0.08), 0.25, 1) sur l'équité **réalisée**, |w_i| ≤ 0.05, lissage
  w_t = 0.6 w_{t−1} + 0.4 k_t w_target,t ; exposition nulle avant t=365 (warm-up vol).
- **Candidat final SYS-E32** : momentum 0.20 + carry 0.80 (statique, sans régime), overlay
  ci-dessus ; gross moyen 0.585, k moyen 0.675 (min 0.10, max 1.0), turnover 0.110/j.

## Résultats OOS clés (net, 2086 j ; détail des 36 essais dans `reports/SYS.json`)
| id | config | Sharpe | t | DSR(36) | DSRcum(83) | maxDD | ×2 | turn | sous-périodes |
|---|---|---|---|---|---|---|---|---|---|
| E01 | momentum + overlay | 0.660 | 1.58 | 0.45 | 0.22 | 0.184 | 0.617 | 0.036 | [1.23, 0.85, −0.31] |
| E02 | momentum + overlay sans throttle | 0.893 | 2.13 | 0.67 | 0.42 | 0.245 | 0.839 | 0.065 | [1.59, 0.86, 0.32] |
| E03 | carry + overlay | 1.355 | 3.24 | 0.93 | 0.81 | 0.215 | 1.188 | 0.116 | [2.51, 0.09, 1.12] |
| E04 | meta + overlay (plafond 0.05 écrase meta) | 0.676 | 1.62 | 0.46 | 0.23 | 0.147 | 0.599 | 0.035 | [1.22, 1.20, −0.46] |
| E05 | statique M.4/C.2/Meta.4 + overlay | 1.057 | 2.53 | 0.78 | 0.57 | 0.169 | 0.979 | 0.058 | [1.91, 1.21, 0.18] |
| E07 | statique M.5/C.5 + overlay | 1.082 | 2.59 | 0.80 | 0.59 | 0.177 | 0.997 | 0.073 | [2.24, 0.19, 0.54] |
| E08 | gating HMM-2, 4 experts + overlay | 1.011 | 2.42 | 0.75 | 0.53 | 0.198 | 0.907 | 0.070 | [2.29, 0.61, −0.70] |
| E11 | gating seuils-4 (vol×tendance) 4 experts | 1.206 | 2.88 | 0.86 | 0.70 | 0.183 | 1.077 | 0.091 | [2.43, 0.60, 0.25] |
| E13 | statique E05 SANS overlay (ablation) | 1.219 | 2.91 | 0.88 | 0.72 | 0.451 | 1.024 | 0.356 | [1.93, 1.34, 0.24] |
| E14 | carry + overlay sans throttle DD | 1.090 | 2.61 | 0.69 | 0.57 | 0.429 | 0.921 | 0.167 | [2.60, −0.37, 1.05] |
| E15 | carry + overlay sans lissage | 1.181 | 2.82 | 0.76 | 0.64 | 0.218 | 0.981 | 0.132 | [2.42, −0.34, 0.75] |
| E16 | carry + overlay sans plafond | 1.343 | 3.21 | 0.92 | 0.79 | 0.215 | 1.176 | 0.117 | [2.47, 0.09, 1.12] |
| E18 | carry + overlay vol cible 30 % | 1.400 | 3.35 | 0.94 | 0.83 | 0.224 | 1.239 | 0.120 | [2.54, 0.05, 1.21] |
| E20 | statique M.25/C.75 + overlay | 1.508 | 3.60 | 0.94 | 0.88 | 0.197 | 1.368 | 0.105 | [3.07, 0.04, 1.03] |
| E24 | gating seuils-4 M+C+Meta (sans reversal) | 1.457 | 3.48 | 0.92 | 0.85 | 0.191 | 1.330 | 0.089 | [2.53, 1.20, 0.35] |
| E25 | carry lag 2 (robustesse convention) | 1.288 | 3.08 | 0.85 | 0.75 | 0.215 | 1.135 | 0.101 | [2.40, −0.06, 1.12] |
| E29 | M.25/C.75 + overlay vol cible 30 % | 1.582 | 3.78 | 0.950 | 0.907 | 0.203 | 1.447 | 0.108 | [3.15, 0.01, 1.12] |
| **E32** | **M.20/C.80 + overlay (défaut)** | **1.584** | **3.79** | **0.951** | **0.909** | **0.201** | **1.433** | **0.110** | **[3.16, 0.09, 1.12]** |
| E33 | M.35/C.65 + overlay (plateau) | 1.237 | 2.96 | 0.79 | 0.69 | 0.190 | 1.123 | 0.089 | [2.66, −0.17, 0.78] |
| E35 | E24 vol cible 30 % | 1.481 | 3.54 | 0.91 | 0.85 | 0.205 | 1.358 | 0.095 | [2.63, 1.15, 0.33] |
| E36 | M.25/C.75 SANS overlay (ablation) | 1.307 | 3.12 | 0.83 | 0.74 | 0.436 | 1.105 | 0.243 | [2.96, 0.22, 0.82] |

E32 par année : 2020 2.16, 2021 4.04, 2022 0.44, 2023 1.44, 2024 0.44, 2025 0.33, 2026 1.70
(toutes positives). E32 : gross 4.67 bps/j, frais −0.66, funding +2.88, net 6.89 bps/j ;
Sharpe brut (0 coût) 1.735. Décomposition : **~42 % du P&L net est du funding**.

## Verdict contre OBJECTIVE (SYS-E32)
| Critère | Seuil | Valeur | Statut |
|---|---|---|---|
| Sharpe net OOS | ≥ 0.8 | 1.584 | ✔ |
| t | ≥ 2 | 3.79 | ✔ |
| DSR (n_trials SYS = 36) | ≥ 0.95 | 0.951 | ✔ (limite) |
| **DSR (n_trials TOTAL cumulé = 83)** | **≥ 0.95** | **0.909** | **✘** |
| maxDD | < 0.25 | 0.201 | ✔ |
| Sharpe coûts ×2 | ≥ 0.8 | 1.433 | ✔ |
| bat tsmom_30 (0.741) / random (−0.239) | — | 1.584 | ✔ |
| turnover ≤ 1.0/j | ≤ 1.0 | 0.110 | ✔ |
| ≥ 2/3 sous-périodes positives | ≥ 2 | 3/3 (3.16 / 0.09 / 1.12) | ✔ |
| réplication ≥ 3 variantes | — | 4 variantes plateau : E32 1.584, E29 1.582, E20 1.508, E31 1.508 (min E33 1.237, max 1.584 ; écart-type 0.13) | ✔ |
| reproductible + testé | — | `run.py`, 8 tests verts, seeds fixées | ✔ |

**Conclusion** : au sens littéral d'OBJECTIVE (« DSR ≥ 0.95 sur le n_trials TOTAL cumulé »),
le candidat **échoue** (DSR cumulé 0.909, il faudrait ~1.71 de Sharpe à n = 83). Avec le DSR
sur les seuls essais du chantier (n = 36), E32 passerait tous les seuils. Verdict retenu :
**NO-GO**, candidat fort à trancher par l'orchestrateur (le hold-out n'a pas été ouvert).

## Ablations (ce que chaque brique apporte)
- **Overlay (bloc risque)** = levier n°1 confirmé : E05 0.451 → 0.169 ; E36 0.436 → E20 0.197 ;
  carry brut 0.520 → 0.215 ; momentum brut 0.491 → 0.184. Le throttle de DD est décisif :
  carry E14 sans throttle DD 0.429 vs E03 0.215 (et Sharpe 1.09 → 1.36) ; E26 (E11 sans
  throttle) DD 0.296 vs 0.183. Sur momentum seul il coûte du Sharpe (E02 0.893 vs E01 0.660) :
  le throttle est path-dependent (whipsaw), à surveiller.
- **Lissage (turnover)** : carry E15 sans lissage Sharpe 1.181 vs E03 1.355 (turnover 0.132→0.116) ;
  les frais pèsent.
- **Plafond |w_i| 0.05** : neutre sur carry (E16 1.343 vs E03 1.355) mais **écrase l'expert meta**
  (gross 0.08, E04 0.676) ; relevé à 0.15, meta redevient utile (E28 1.409 vs E11 1.206).
- **Gating / régime** : HMM-2 n'améliore pas le statique (E08 1.011 < E05 1.057) ; seuils
  4 états (vol×tendance) apprennent une structure lisible (reversal en stress-down 0.65, meta
  en stress-up 0.43, carry en calme-up 0.59) et donnent E24 1.457 / E35 1.481, avec des
  sous-périodes plus équilibrées ([2.63, 1.15, 0.33] vs [3.16, 0.09, 1.12]) mais un Sharpe
  global inférieur à E32. Le régime apporte de la robustesse inter-périodes, pas du Sharpe global.
- **Experts** : carry seul + overlay 1.355 ; momentum seul 0.660–0.893 ; meta seul 0.676
  (écrasé par le plafond) ; M+C 20/80 1.584 > carry seul 1.355 > M+C 35/65 1.237 → le momentum
  diversifie le carry (~25 % optimal, plateau 20–25 %) ; reversal n'apporte rien dans le gating.
- **Robustesse convention funding** : carry lag 2 = 1.288 (vs 1.355) ; E32 refacturé en f_{t+1}
  (économiquement correct) : Sharpe 1.525, t 3.65, DD 0.206, ×2 1.374 — reste au-dessus des seuils.

## 3 raisons de ne pas croire
1. **Multiple testing / DSR cumulé.** 36 essais SYS + 47 v0 = 83 configurations ; DSR 0.909.
   E32 est le maximum d'une famille de variantes très corrélées (PBO CSCV 0.548 sur 17
   configs statiques) : une partie du 1.584 est de la sélection. Le plateau E20/E29/E31/E32
   (1.51–1.58) suggère un vrai effet, mais pas à la hauteur exigée.
2. **C'est surtout du carry de funding, exposé à la convention et aux squeezes.** ~42 % du net
   vient du funding encaissé (2.88 bps/j sur 6.89), le prix ne contribue que 4.67 bps/j. Le
   moteur facture w_t·f_t (convention du juge) ; en f_{t+1} le Sharpe tombe à 1.525. Le
   sous-régime 2022-06 → 2024-06 est plat (Sharpe ~0.09) : deux ans sans gain ; 2021 (+)
   et 2026 portent une large part du résultat. Les anomalies de funding (jusqu'à ±38 %/j) et
   un univers de 44 noms/j limitent la capacité.
3. **maxDD 0.201 et Sharpe 1.58 sont fragiles au chemin.** Le throttle DD a coûté 0.23 de
   Sharpe au momentum (whipsaw) et le gating par régime est sensible au bruit des états
   (HMM : corr 0.19 avec la vol future seulement, 0.62 avec la vol courante). Un maxDD de
   0.201 sur 2086 j reste proche de 0.25 : un choc de corrélation (alt-crash) peut le percer.
   La dispersion inter-variantes (1.24–1.58) est du même ordre que la marge au seuil.

## Livrables / repro
`approaches/systeme/{LIT.md, README.md, REPORT.md, CHECKPOINT.md, trials.jsonl, preregister*.py,
run.py, diagnose.py, src/*.py, tests/test_systeme.py, results/*.json}` ; `reports/SYS.json`,
`reports/SYS.md`. Repro : `"$PY" -m pytest approaches/systeme/tests -q` (8 verts) ;
`"$PY" -m approaches.systeme.run --out reports/SYS.json` (~3 min) ; `"$PY" -m approaches.systeme.diagnose`.
