# A9 — Le Lecteur (sentiment/événement point-in-time, sans clé API)

## Verdict

**NO-GO** — essai primaire **A9-E01** : Sharpe net OOS dev **0.443**, t **1.060**,
DSR **0.503**, maxDD **0.830**, Sharpe coûts ×2 **0.432**, turnover **0.030**.
Aucun seuil de survie COMMON n'est atteint. `n_trials = 4` (tous pré-enregistrés
avant évaluation dans `trials.jsonl`, chaîne de hachage vérifiée). Résultat
exploratoire honnête : l'historique news actif-par-actif gratuit n'existe pas.

## Hypothèse

Un score de sentiment/événement extrait de news horodatées améliore la prédiction
cross-section (ou le timing de marché) en OOS. Contrainte : aucune clé API.

## Sources explorées et contrainte d'historique

| Source (sans clé) | Accès | Historique | Utilisable en dev ? |
|---|---|---|---|
| alternative.me Fear & Greed | OK (`/fng/?limit=0`) | quotidien 2018-02-01 → 2026-12-22 | **Oui** (tronqué ≤ 2026-05-31) |
| GDELT DOC 2.0 (`mode=artlist`) | OK mais rate-limit (1 req/5 s) | ≈ 3 derniers mois | Non : recouvre le hold-out |
| RSS Cointelegraph | OK | quelques jours | Non : recouvre le hold-out |
| RSS CoinDesk | bloqué (checkpoint Vercel) | — | Non |
| CoinGecko trending | récent | — | Non |

- La fenêtre GDELT/RSS disponible en décembre 2026 (≈ 3 mois) tombe **entièrement
  dans le hold-out 2026-06-01 → 2026-12-21** : interdite au développement.
- Seul historique long = **Fear & Greed global** (marché/BTC), pas actif-spécifique :
  le z-score cross-section est impossible ; on teste un **timing global** appliqué au
  panier top-50 (explicitement permis par le brief : « ou le timing BTC »).
- Le pipeline news (mapping ticker→symbole, lexique, agrégation journalière, lag
  strict) est implémenté et testé sur fixtures (`src/news.py`) mais **non évalué**.
- Données stockées : `data/fng_history.csv` (3 038 lignes, 2018-02-01 → 2026-05-31).

## Protocole (celui du juge)

- Panel `crypto_1d` + `funding_1d`, **tronqué à `ts <= 2026-05-31`** avant features,
  labels, splits et évaluation : le hold-out 2026-06-01 → 2026-12-21 n'est jamais lu.
- Univers : top 50 par `quote_volume` médian 30 j (rank ≤ 50), historique ≥ 30 j,
  poids renormalisés `|w| = 1` chaque jour (règle de `tools/run_baselines.py`).
- Coûts : taker 5 bps + slippage 1 bp sur le turnover, funding journalier facturé
  aux poids ; stress ×2 ; walk-forward purgé train 365 / test 90 / embargo 7.
- OOS développement = union des fenêtres test = **2 086 jours du 2020-09-14 au
  2026-05-31** (panel dev : 2 458 dates, 2019-09-08 → 2026-05-31).
- Features FNG : `score = (v-50)/50 ∈ [-1,1]`, moyenne 7 j, z-score glissant 365 j
  (min 180), variation 7 j. **Décalage strict d'un jour** : la feature de la barre
  `t` n'utilise que des observations horodatées `< t` (bucket news J → barre J+1).
- Essais pré-enregistrés (`preregister_trials.py`) avant tout calcul de performance.

## Essais évalués (nets de coûts, OOS développement, n_trials = 4)

| id | règle | Sharpe | t | DSR | maxDD | turnover | total ret | Sharpe ×2 |
|---|---|---|---|---|---|---|---|---|
| **A9-E01** (primaire) | FNG z>0 → long panier top-50, sinon cash | **0.443** | 1.060 | 0.503 | 0.830 | 0.030 | +0.599 | 0.432 |
| A9-E02 | FNG z>0 long / z<0 short panier | 0.300 | 0.717 | 0.369 | 0.950 | 0.059 | −0.509 | 0.285 |
| A9-E03 | contrarien brut : FNG<25 long, >75 short | −0.679 | −1.624 | 0.004 | 0.971 | 0.114 | −0.952 | −0.724 |
| A9-E04 | logistique walk-forward (4 features FNG) | −0.527 | −1.260 | 0.010 | 0.977 | 0.128 | −0.969 | −0.568 |

Seuils COMMON : Sharpe ≥ 0.8 ; t ≥ 2 ; DSR ≥ 0.95 ; maxDD < 0.25 ; Sharpe ×2 ≥ 0.8 ;
battre `tsmom_30` (référence S0 0.80 / t 2.00) et `random_5_5`. **Aucun passé.**

## Référence — baselines recalculées sur la même fenêtre dev

| baseline | Sharpe | t | maxDD | turnover |
|---|---|---|---|---|
| equal_weight | 0.308 | 0.736 | 0.948 | 0.025 |
| tsmom_30 | 0.741 | 1.770 | 0.491 | 0.182 |
| tsmom_90 | 0.228 | 0.544 | 0.875 | 0.111 |
| reversal_5 | −0.159 | −0.380 | 0.888 | 0.447 |
| carry_7 | 0.248 | 0.593 | 0.997 | 0.219 |
| random_5_5 | −0.239 | −0.571 | 0.989 | 1.285 |

E01 fait mieux que `equal_weight` (+0.443 vs +0.308) mais reste loin de `tsmom_30`
(0.741) et des seuils. Le meilleur des 4 essais est E01 lui-même : pas de sélection
a posteriori à la hausse.

## Lecture des résultats

- E01 est long 53 % des jours OOS, avec seulement 36 changements de régime en 5,7 ans
  et une corrélation de 0.69 avec `equal_weight` : c'est surtout un overlay risk-on.
- Performance très concentrée : Sharpe annuel 2020 (partiel) 1.48, 2021 2.91, puis
  2022 −1.76, 2023 +1.45, 2024 −0.59, 2025 −0.71, 2026 (jan–mai) −1.76. Le drawdown
  max de 83 % est rédhibitoire et cohérent avec un signal de régime instable.
- Le modèle logistique E04 et le contrarien E03 sont négatifs : sur cet échantillon,
  le sentiment global ne porte pas d'alpha nets de coûts comparables aux baselines.

## 3 raisons de ne pas croire

1. **Circularité et pauvreté de la source.** Le seul historique long gratuit est le
   Fear & Greed Index, construit en partie à partir de la volatilité et du momentum
   BTC : il mesure un régime de prix autant qu'un sentiment. Zéro information
   actif-spécifique : on n'évalue pas « Le Lecteur » lisant des news, mais un proxy
   global de risque.
2. **Puissance statistique illusoire.** 36 changements de régime, t = 1.06, DSR = 0.50
   avec n_trials = 4 ; la performance est portée par 2020-2021 et négative sur les
   trois dernières années développement. À l'inverse, les échecs E03/E04 pourraient
   aussi n'être que du bruit d'échantillon (un seul chemin de marché).
3. **Choix de jugement et multiplicité restante.** Univers top-50 reconstitué sur le
   volume contemporain, panier unique équipondéré, et de nombreux degrés de liberté
   (fenêtres 7/365, seuils 0/25/75, features) ne sont pas comptés dans n_trials.
   Un GO aurait exigé une source news historique payante/archivée (ex. flux avec
   titres horodatés 2019→) et un vrai score actif-par-actif.

## Reproductibilité

```bash
PY="C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe"
"$PY" -m pytest approaches/a9_lecteur/tests -q     # 18 tests verts (dont no-lookahead)
"$PY" approaches/a9_lecteur/run.py --out reports/A9.json
```

`trials.jsonl` ne doit pas être modifié (chaîne de hachage) ; `preregister_trials.py`
refuse de réécrire si le fichier contient déjà des essais.
