# LABELS — OROCHI FX intraday (M3)

Implémentation : `labels/fx_labels.py` — `build_labels(panel, tf)`.
Sorties (hors git, `data/labels/`) : `fx_1h_labels.parquet` (1 856 977 × 16), `fx_4h_labels.parquet`
(481 699 × 16). Reproduction : `"$PY" tools/build_labels.py` → `reports/LABELS_STATS.json`.

## Définitions

Pour un instrument, sur sa propre séquence de barres (gère les trous des métaux) :

| code | formule |
|---|---|
| **L1** `l1_{h}` | $r_{t,h} / (\sigma_t\sqrt{h})$ avec $r_{t,h}=close_{t+h}/close_t-1$ et $\sigma_t$ = std des `ret_1` sur `sigma_w` barres (96 en 1h, 24 en 4h) |
| **L1cs** `l1cs_{h}` | L1 − moyenne cross-section par date (variante dollar-neutre) |
| **L3** `l3_{h}` | triple-barrière : barrières $close_t(1\pm k\sigma_t\sqrt{h})$, $k=1{,}5$ ; **+1** si la haute est touchée la 1ʳᵉ, **−1** si la basse, **0** sinon (timeout ou les deux dans la même barre = ambigu, conservateur) |
| **L5** `l5_{h}` | $\log\sqrt{\tfrac1h\sum_{j=1}^{h} ret1_{t+j}^2}$ (log de la vol réalisée forward) |

Horizons (barres) : **1h → 1, 4, 8, 24** (1 h → 24 h) · **4h → 1, 2, 6, 12** (4 h → 48 h).

## Distribution (sur tout l'échantillon)

| TF | h | L3 +1 | L3 −1 | L3 0 | L3 NaN | std(L1) | moy(L5) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1h | 1 | 11,5 % | 11,7 % | 76,6 % | 0,13 % | 3,95 | −7,78 |
| 1h | 4 | 12,0 % | 12,5 % | 75,4 % | 0,13 % | 3,77 | −7,23 |
| 1h | 8 | 12,5 % | 13,0 % | 74,4 % | 0,14 % | 3,62 | −7,11 |
| 1h | 24 | 13,6 % | 13,9 % | 72,4 % | 0,16 % | 3,67 | −6,97 |
| 4h | 1 | 13,1 % | 13,6 % | 73,2 % | 0,13 % | 4,87 | −7,09 |
| 4h | 2 | 13,9 % | 14,4 % | 71,5 % | 0,13 % | 4,54 | −6,71 |
| 4h | 6 | 15,5 % | 15,8 % | 68,6 % | 0,16 % | 5,08 | −6,41 |
| 4h | 12 | 16,0 % | 16,2 % | 67,7 % | 0,19 % | 5,06 | −6,33 |

- classes L3 quasi symétriques (+1 / −1 à ±0,5 pt) ; NaN = warm-up σ + queue de série (h barres).
- `std(L1) ≈ 3,7–5,1` : rendements normés par une σ estimée sur fenêtre → queues épaisses attendues.

## Règles de purge (walk-forward)

- fenêtre du label = barres `t+1 … t+h` ⇒ un fold de test démarrant à la position `p` (dans la
  série de l'instrument) ne peut garder en train que les positions
  `t ≤ p − h − 1` (fin du label strictement avant le test), et on ajoute **1 barre de marge** :
  `purge_last_train_pos(p, h) = p − h − 2` (fonctions `purge_last_train_pos`, `purge_train_mask`).
- sous-échantillonnage : **1 label toutes les h barres** (à appliquer par les approches) ;
- winsorisation ±3 (modèles) ; week-ends conservés.

## Vérifications (G3 — `tests/test_labels.py`, 16 tests)

- `l1` recalculé à la main = colonne (formule exacte) ;
- `l3` comparé **cas par cas** à un calcul manuel boucle par boucle (3 seeds × 3 horizons) ;
- barre ambiguë (haut et bas touchés dans le même pas) ⇒ 0 ;
- `l5` recalculé à la main ; NaN de queue ; NaN de warm-up ;
- `l1cs` moyenne nulle par date ; `l1cs` = `l1` demeanée ;
- `purge_last_train_pos` / `purge_train_mask` : aucune ligne train dont le label chevauche le test ;
- parquet complet : 1 856 977 lignes, 25 symboles, 16 colonnes, classes L3 équilibrées.
