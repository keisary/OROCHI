# A6 — Le Joueur (PPO) — Rapport final v2 (deep-dive)

**Verdict : NO-GO** — `n_trials = 3` pour A6 (E01, E02 v0 ; E03 v2), **n_trials cumulé projet = 116**
(115 avant A6-E03 + E03), chaîne de pré-enregistrement valide (`trials.jsonl`).
DEV ≤ 2026-05-31 ; hold-out 2026-06-01 → 2026-12-21 jamais lu.

## Hypothèse
Un agent PPO (acteur-critique par actif, poids |w|₁=1 dollar-neutres) lisant 21 features
cross-section causales et ses poids courants, récompensé par le rendement net (coûts 6 bps +
funding) moins risque, apprend une politique robuste multi-régime passant tous les seuils
OBJECTIVE (Sharpe ≥ 0.8, t ≥ 2, DSR ≥ 0.95, maxDD < 0.25, ×2 ≥ 0.8, turnover ≤ 1,
≥ 2/3 sous-périodes positives).

## Ce que le deep-dive a fait
1. `LIT.md` + `DIAGNOSTIC.md` : v0 reproduit exactement sur CUDA (0.7983) ; frais = 40 % de
   l'edge, funding short = +3.05 bps/j, sous-périodes S1 3.49 / S2 −1.54 / S3 +0.15,
   seeds 0.64 / 0.65 / −0.39, maxDD 0.61, noms appris = taker/vol7/carry (morts après 2022).
2. Features v2 (21, causales, z cross-section ±5) : ret1/3/7/14/30/60/90,
   `mom`=ret30+ret60+ret90, vol7/30, volratio, range, taker, log_trades, log_qv, qv_rel30,
   funding, fund_mean7/30, age, beta_btc.
3. Env/PPO v2 : lissage d'exécution κ, cap |w_i|≤c, shaping risque (var_scale, HHI, DD,
   turnover), prior fixe sur `mom`, α·w_prev, 60 itérations ; 16 tests verts (dont
   no-lookahead features v2, causalité du vol targeting, seeds déterministes).
4. **Tuning nested inner uniquement** (`tune_inner.py`, 27 configs × 12 folds × 2 seeds ;
   fenêtres 270 j train / 7 j embargo / 87 j val dans la fenêtre train de chaque fold,
   aucun OOS) → `results/tune_inner_v2*.json` ; sélection `select_inner.py` →
   `results/selection_inner.json`.

## Sélection de la config finale (inner seulement)
Critère annoncé : argmax `val_sharpe_pooled` (départage turnover croissant). Top 5 / 27 :

| config | inner Sharpe pooled | fold_mean | fold_med | folds+ | turnover | DD inner |
|---|---|---|---|---|---|---|
| **v2_sm0.2_pr0.5_vt10_it60** | **0.580** | 0.447 | 1.181 | 8/12 | 0.046 | 0.292 |
| v2_sm0.2_pr0.5_vt10 | 0.565 | 0.443 | 1.264 | 7/12 | 0.044 | 0.314 |
| v2_sm0.2_pr0.5_vt08 | 0.560 | 0.426 | 1.281 | 7/12 | 0.035 | 0.204 |
| v2_sm0.2_pr0.5_cap08_vt10 | 0.501 | 0.407 | 1.008 | 8/12 | 0.047 | 0.298 |
| v2_sm0.2_linear_vt10 | 0.465 | 0.299 | −0.069 | 6/12 | 0.078 | 0.346 |

- Retenue : `smooth 0.2`, `prior_scale 0.5` sur `mom`, `iterations 60`, overlay VT cible
  10 % / 30 j / levier [0.2, 2.0], 5 seeds par fold.
- **Ancre** (`anchor_inner.py`, mêmes fenêtres inner) : momentum composite + VT10 = **0.953**
  (DD 0.163, turnover 0.061) ; mom brut 0.947 ; VT08 0.980. Le PPO v2 reste **sous son propre
  prior** : le résidu appris par l'acteur dégrade le signal en validation interne.
  Stage 2 (prior 1.5–3.0) : pooled ≤ 0.455.

## Protocole OOS (A6-E03, pré-enregistré avant tout calcul OOS)
Walk-forward purgé 365/90/7, 24 folds, 5 seeds/fold (ensemble = moyenne des poids
déterministes renormalisée |w|₁=1), OOS 2085 j 2020-09-14 → 2026-05-30, univers top-50,
coûts taker 5 + slippage 1 bps, funding, `summarize_metrics(n_trials=3)`. Run : 120
entraînements CPU (12 workers), 379 s.
**Écart d'implémentation signalé** : le vol targeting est appliqué par seed puis `renorm_rows`
sur la moyenne des 5 seeds — ce qui annule son levier (gross moyen seed post-VT 0.45 →
ensemble 1.00 ; `raw_no_overlay` ≈ overlay : 0.795 vs 0.800). E03 évalue donc en pratique la
politique ensemble **sans VT effectif** (vol réalisée 41 %/an). Par invariance d'échelle, un VT
effectif ne changerait ni Sharpe, ni t, ni DSR, ni ×2 ; il n'aurait pu corriger que le maxDD.

## Résultats (dev ≤ 2026-05-31, net de coûts)

| essai | config | Sharpe | t | DSR | maxDD | ×2 | turnover | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| A6-E01 (v0) | défaut 9 features, 3 seeds | 0.798 | 1.91 | 0.918 (n=2) | 0.612 | 0.262 | 0.632 | +168 % | NO-GO |
| A6-E02 (v0) | init_alpha 0.5, lr 1e-2, σ→−2.3 | 0.537 | 1.28 | 0.776 (n=2) | 0.509 | −0.133 | 0.816 | +85 % | NO-GO |
| **A6-E03 (v2)** | 21 f., prior mom 0.5, κ 0.2, 60 it., 5 seeds, VT10 | **0.800** | **1.91** | **0.869 (n=3) / 0.239 (n=116)** | **0.424** | **0.761** | **0.072** | **+309 %** | **NO-GO** |

Portes E03 : Sharpe ≥ 0.8 → ✘ (0.79995) ; t ≥ 2 → ✘ (1.91) ; DSR ≥ 0.95 → ✘ (0.869 local ;
**0.239 cumulé**) ; maxDD < 0.25 → ✘ (0.424) ; ×2 ≥ 0.8 → ✘ (0.761) ; turnover ≤ 1 → ✔
(0.072) ; bat tsmom_30 (0.741) et random (−0.239) → ✔ ; ≥ 2/3 sous-périodes positives → ✔
(3/3). **5 portes échouent** → NO-GO.
Seeds individuels : 0.533 / 0.584 / 0.593 / 0.612 / 0.620 (médiane 0.593, σ 0.034) ;
l'ensemble fait 0.800.

Sous-périodes : S1 0.728 (+37 %, DD 0.266), S2 0.630 (+26 %, DD 0.284), S3 1.034 (+136 %,
DD 0.372) — 3/3 positives.
Années (Sharpe) : 2020 +4.09, 2021 +0.82, 2022 −1.57, 2023 +1.35, 2024 +0.22, 2025 +0.19,
2026 +2.62 (total 2026 +160 % en 5 mois).
Décomposition (bps/j) : brut +4.57, frais −0.44, funding **reçu +4.85**, net **+8.98** ;
vol 41 %/an ; Sharpe brut seul 0.41. 54 % du P&L vient du funding (short high-funding).
Poids appris : corr cross-sectionnelle moyenne avec `mom` **0.905**, ret90 0.878, ret60 0.794,
ret30 0.531, vol30 0.385 ; recouvrement avec le prior momentum seul **0.905** ; avec E01
−0.04 ; HHI 0.037, max|w| moyen 8.8 %, 21 long / 29 short noms. MaxDD du 2021-11-23 au 2023-03-10.

## Ce qui a été appris (réutilisable)
- Le lissage κ=0.2 + prior momentum divise le turnover par 9 (0.632 → 0.072) et ×2 coûts
  redevient presque neutre (0.262 → 0.761) ; maxDD 0.612 → 0.424. Vrai progrès structurel —
  mais le Sharpe reste 0.80 et 5 portes échouent.
- Le PPO avec prior momentum converge vers… le momentum : l'acteur résiduel n'ajoute aucun
  signal (inner 0.58 vs ancre 0.95 ; overlap OOS 0.905). Pour le chantier composite, la brique
  est le momentum composite (30/60/90) + VT + lissage, pas l'agent.
- Seeds bien plus stables qu'en v0 (0.53–0.62 vs −0.39–0.65) : 5 seeds + 60 itérations +
  lissage réduisent la variance d'entraînement.
- Le DSR cumulé (n=116) est un mur : un Sharpe ~1.0 ne suffit plus (il faudrait ≈ 1.55–1.60).
  Aucune variante de cette famille n'est candidate sans un Sharpe OOS ≳ 1.5.

## 3 raisons de ne pas croire
1. **Le "signal" est le prior momentum, pas le PPO.** Overlap 0.905 avec un simple z-score
   `mom`, inner 0.58 contre 0.95 pour l'ancre : le résidu appris est du bruit. Le 0.80 OOS est
   celui du momentum+overlays, déjà connu (tsmom 0.741) — sans edge nouveau.
2. **Multi-testing et DSR cumulé : 0.239 à n=116** (0.869 même au local n=3), 27 configs tunées
   en inner + scans exploratoires v0 (signal, overlay) qui ont guidé le design sans être des
   essais OOS : la probabilité que 0.80 soit de la chance sélectionnée est très élevée.
3. **Écart inner/OOS et fragilité** : VT annulé par la renormalisation de l'ensemble (gross 1.0,
   vol 41 %, maxDD 0.424) ; Sharpe 0.79995 < 0.8 d'un cheveu, t 1.91 < 2, ×2 0.761 < 0.8 — tout
   est à la frontière ; P&L dépendant du funding (short high-funding, exposé aux squeezes)
   comme en v0 ; 2022 négatif (−27 %) et 2026 porte +160 %.

## Livrables
`approaches/a6_joueur/` : `LIT.md`, `DIAGNOSTIC.md`, `src/` (data v2, env, model, ppo,
pipeline), `tests/` (16 verts), `tune_inner.py`, `anchor_inner.py`, `select_inner.py`,
`analyze_e03.py`, `run.py`, `trials.jsonl` (3 essais, chaîne valide), `results/`
(tune_inner_v2*.json, selection_inner.json, e03_analysis.json, run_e03.log,
final_weights.npz, a6_results_v2.json, diag_e01_cuda.npz), `REPORT.md`, `README.md`.
Repro : `PY313 -m approaches.a6_joueur.run --out reports/A6.json` (~6,5 min, 12 workers CPU)
→ `reports/A6.json`, `reports/A6.md`.
