# A6 — DIAGNOSTIC v0 (A6-E01) et données

Reproduction exacte : `diag_v0.py --device cuda --seeds 0,1,2` → mêmes chiffres que v0
(Sharpe 0.7983, t 1.908, DSR 0.9179, maxDD 0.6119, turnover 0.6315, ×2 0.2622,
total +168.3 %). Poids et rendements sauvegardés : `results/diag_e01_cuda.npz`
(analyse : `results/diag_e01_cuda_analysis.json`).

## 1. Décomposition économique (OOS 2085 j, 2020-09-14 → 2026-05-30)

| poste | bps/jour | annualisé approx. |
|---|---|---|
| brut (prix) | +6.38 | +23.3 % |
| frais (6 bps × turnover 0.632) | −3.79 | −13.8 % |
| funding (reçu, poids · f < 0) | +3.05 | +11.1 % |
| **net** | **+5.65** | **+20.6 %** |

- Vol annualisée réalisée 25.8 % ; Sharpe brut seul (0 coût, 0 funding) 0.938 ;
  le funding ajoute l'essentiel de l'edge, les frais en mangent 40 %.
- HHI moyen 0.031 (≈ 32 noms effectifs), max |w| moyen 6.4 %, long 24.5 / short 25.1 noms :
  la politique est déjà diversifiée ; le plafond de concentration n'est pas le levier
  principal (cap 0.06 → Sharpe 0.822 seulement).

## 2. Le résultat est un artefact de régime 2020-2021

| sous-période | n | Sharpe | total | maxDD |
|---|---|---|---|---|
| 2020-09-14 → 2022-06-30 | 655 | **3.49** | +402 % | 0.092 |
| 2022-07-01 → 2024-06-30 | 731 | **−1.54** | −44 % | 0.472 |
| 2024-07-01 → 2026-05-30 | 698 | **+0.15** | −0.4 % | 0.384 |

Par année : 2020 +3.19, 2021 +4.57 (+247 %), 2022 +0.36, 2023 −1.32 (−20 %),
2024 −1.76 (−35 %), 2025 +0.36, 2026 +0.42. **1/3 sous-périodes positives**, maxDD 0.612
du pic 2022-05-15 au creux 2026-03-01 (lente érosion sur 4 ans, pas un krach).

## 3. Ce que la politique a appris (corrélation cross-section poids × features)

| feature | corr moyenne | lecture |
|---|---|---|
| taker_z (taker_buy/volume) | **+0.47** | long flow acheteur agressif |
| vol7 | **−0.40** | long basse volatilité |
| funding_z | **−0.35** | short funding élevé (carry) |
| qv_z | +0.20 | long gros volume |
| ret1 | +0.15 | léger momentum 1 j |
| ret30 | +0.07 | **quasi aucun momentum 30 j** |

Exposition identique sur le replay CPU (taker +0.43, vol7 −0.46, funding −0.31) → ce
profil est robuste au bruit d'entraînement. Mais ces anomalies (taker flow, low-vol,
carry) ont péri après 2022 : le scan de signaux simples montre taker +2.44 en S1 puis
−0.50 / −0.51 en S2/S3 ; carry +2.88 puis +0.19 / −0.18 ; low-vol +0.77/+0.62/+0.31 ;
alors que le momentum 30 j est positif dans les 3 sous-périodes (+1.39/+0.74/+0.94,
Sharpe 0.974, turnover 0.262, ×2 0.884) et le composite 30/60/90 donne Sharpe 1.043,
×2 0.973, turnover 0.186, DD 0.498.

## 4. Fragilité aléatoire (seeds / RNG)

- Seeds CUDA individuels de E01 : Sharpe 0.643, 0.649, **−0.392** ; l'ensemble à 3
  seeds donne 0.798 (la moyenne des poids n'est pas la moyenne des Sharpe).
- **Même code, mêmes seeds, CPU au lieu de CUDA** (flux RNG différent) : Sharpe **0.456**,
  t 1.09, maxDD 0.734, ×2 −0.016. Les Sharpe in-sample par fold/seed vont de −2.4 à +4.6.
- Conclusion : la variance d'entraînement domine le signal ; 40 itérations PPO pleine
  batch sur 365 j sur-apprennent le bruit d'exploration. Il faut plus de seeds, du
  lissage d'exécution, un split de validation interne et un signal robuste.

## 5. Que font les overlays post-hoc sur les poids E01 (diagnostic exploratoire) ?

| overlay | Sharpe | maxDD | ×2 | turnover |
|---|---|---|---|---|
| E01 brut | 0.798 | 0.612 | 0.262 | 0.632 |
| lissage κ=0.3 | 0.872 | 0.433 | 0.689 | 0.196 |
| lissage κ=0.5 | **0.922** | 0.478 | 0.641 | 0.312 |
| lissage κ=0.3 + cap 0.06 | 0.864 | 0.461 | 0.669 | 0.238 |
| vol targeting 15-30 % (seul) | 0.44–0.49 | 0.52–0.76 | < 0 | 0.50–0.92 |

→ Le lissage réduit le turnover ×3 et améliore le Sharpe (+0.12), mais DD reste 0.43–0.48
et ×2 0.64–0.69 : un overlay ne répare pas un signal qui meurt en 2022. Le vol targeting
sur les rendements réalisés de E01 **dégrade** (la bonne période 2020-21 était plus
volatile que la mauvaise période 2022-24). En revanche, sur un signal momentum robuste
(scan overlay), le vol targeting 10 % donne Sharpe 1.092, **maxDD 0.223**, ×2 0.992,
turnover 0.067, sous-périodes [+1.18, +0.83, +1.26] — cible du deep-dive.

## 6. Impératifs pour la v2

1. Signal robuste multi-régime : features momentum (ret30/60/90 + composite), ne pas
   laisser le PPO sur-apprendre taker/carry/low-vol des fenêtres 2020-21 ; prior momentum
   ou régularisation, sélection par validation interne (nested).
2. Exécution : lissage κ ~ 0.2–0.4, éventuel cap 6–8 %.
3. Risque : vol targeting causal cible ~10 % (post-hoc, seulement si validé en interne),
   reward avec pénalité variance/drawdown/HHI à l'échelle journalière.
4. Entraînement : ≥ 5 seeds ensemblistes par fold, tuning nested dans la fenêtre train
   (270 j train / 7 j embargo / 87 j val), aucun choix sur l'OOS.
5. Évaluer : sharding complet des critères OBJECTIVE (sous-périodes, turnover, ×2, seeds).
