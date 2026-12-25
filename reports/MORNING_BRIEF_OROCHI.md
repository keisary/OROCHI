# MORNING BRIEF — OROCHI v2 — nuit du 24→25 décembre 2026

## En une phrase
**7 expériences exploratoires** de la nouvelle approche **A4 ST-CGAT** (TCN + régime FiLM + CGAT + exogènes,
ensemble 5 seeds, GPU) sur **DEV uniquement** : **aucune n'est positive** → **ne pas pré-enregistrer d'essai
officiel, ne pas ouvrir le hold-out** ; `registry/trials.jsonl` reste à **35 essais**.

## Construit cette nuit (`approaches/a4_st_cgat/`)
- `dataset.py` : 4h DEV — cible unique **L1cs plancher σ q10** ; **75 features** (100 − 25 doublons |r|>0,90) ;
  **4 exogènes** (`x_carry`, `x_carry_chg30`, `x_cot`, `x_cot_chg30`) ; **13 features de régime** non centrées
  (rv_basket, disp24, corr_basket, spread_med, vix_log, vix_chg5, dxy_ret5, us_slope, spx_ret5, gold_ret5,
  wti_ret5, hour sin/cos) ; cache `data/a4/dataset_4h.npz` (90 Mo).
- `model.py` : fenêtre causale T=24 → `Linear(79→32)` → 2 blocs conv1d causaux résiduels (k=3, dilations 1-2,
  BN/ReLU/dropout) → **FiLM(régime)** → 25 nœuds instruments + 11 devises → **2 couches GAT biparti** → tête scalaire ;
  variante `curl` : tête sur les 11 devises → forces f_c, score(b/q)=f_b−f_q.
- `train.py` : loss **IC Pearson cross-section** ou **utilité nette** (Sharpe net avec coût réel c_i|Δw_i|) ;
  early stopping sur **val IC** ; 5 seeds en ensemble ; 9 folds purgés (purge h+2, stride=h).

## Résultats DEV (9 folds, coûts réels ; sondage extrême : XAGUSD 13,6 bps)

| exp | IC OOS | Sharpe net | brut | ×2 | folds+ | seeds (moy ± σ) | turn./j |
|---|---:|---:|---:|---:|---:|---:|---:|
| A4-E01 | -0.0061 | -0.238 | 0.314 | -0.785 | 4/9 | -0.377 ± 0.529 | 0.535 |
| A4-E02 | -0.0422 | -0.451 | -0.305 | -0.594 | 0/9 | -0.415 ± 0.201 | 0.047 |
| A4-E03 | -0.0030 | -0.329 | 0.198 | -0.850 | 4/9 | -0.427 ± 0.450 | 0.531 |
| A4-E04 | -0.0234 | -0.149 | 0.094 | -0.392 | 4/9 | -0.118 ± 0.640 | 0.237 |
| A4-E05 | -0.0011 | -0.316 | -0.187 | -0.443 | 3/9 | -0.029 ± 0.469 | 0.129 |
| A4-E06 | -0.0313 | -1.163 | -0.649 | -1.669 | 1/9 | -0.826 ± 0.258 | 0.551 |
| A4-E07 | -0.0313 | -1.232 | -0.696 | -1.760 | 1/9 | -0.833 ± 0.248 | 0.548 |

## Ce que disent les chiffres
- **Le signal plafonne déjà au screening** : |IC| univarié ≤ 0,019 à h=12 (contre 0,028–0,037 à 5–10 j).
- **Surapprentissage** : sonde fold 0 : train IC 0,008 → 0,197 en 20 epochs, val IC 0,03–0,09, **test IC −0,005**.
  La régularisation renforcée (E06 — d=16, dropout 0,2, wd 1e-3) **empire** l'IC (−0,031).
- **Loss d'utilité nette (E02)** : turnover ÷11 (0,047/j), mais IC −0,042 et net −0,451 → aucun signal appris.
- **Sans XAGUSD (E03)** : aucun gain (net −0,329 vs −0,238). **Horizons 5 j / 10 j (E04/E05)** : IC négatif,
  net −0,15 / −0,32. **Currency-factor (E06/E07)** : les pires (IC −0,031 ; net −1,16/−1,23).
- **Exogènes + régime** : pas d'amélioration mesurable de l'IC OOS.

## Recommandation
**NON** — pas d'essai officiel à pré-enregistrer ; **hold-out jamais ouvert**. Le verrou est le **signal**
(features/horizons), pas l'architecture : S0, A1, A2, A3, A4 convergent vers IC OOS ≈ 0 et un net négatif une
fois les coûts payés. Pistes : horizons courts (1–4 barres 4h) où l'IC existe mais turnover prohibitif ;
données à plus forte information ; horizon mensuel (carry/momentum) ; réduction drastique des coûts.

## Fichiers
`reports/NIGHT_2026-12-25.md` (journal complet, hypothèses pré-écrites, diagnostic 5 points) ·
`reports/a4_st/A4-E01..E07.json` + `.log` · `approaches/a4_st_cgat/*.py` · `diagnostics/night_probe_e01.py`
(sondage overfit) · cache `data/a4/dataset_4h.npz` (non versionné).
