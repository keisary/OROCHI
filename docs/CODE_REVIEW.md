# CODE_REVIEW — OROCHI FX (M1–M3), 2026-12-23

Périmètre : tous les fichiers v2 (9 fichiers de code + 3 fichiers de tests) lus intégralement ;
`archive/v1_crypto` exclu (archive).

## Outillage
- `ruff` 0.16.5 configuré dans `pyproject.toml` (`line-length = 120`, `exclude = archive`,
  `select = E,F,W,B,SIM,I,UP,RUF,C4,PL` avec ignores documentés) → **0 erreur**, `ruff format` appliqué.
- `pytest` : **53 passed** (12 panels + 25 features + 16 labels) en ~16 s.
- Baseline avant review : 51 passed.

## Bugs corrigés

| # | fichier:ligne | bug | correctif | preuve |
|---|---|---|---|---|
| 1 | `features/fx_features.py` (RSI) | `ag / al.replace(0, nan)` : quand aucune baisse (al = 0), le RSI devenait NaN au lieu de 100 | division directe `ag / al` (∞ ⇒ RSI = 100) | `test_rsi_all_up_is_100` (série croissante ⇒ 100) |
| 2 | `features/fx_features.py` (`is_last_bar_week`) | `dow==4 & hour==21` ne couvre que la clôture d'hiver ; en été le dernier bar est 20 h UTC | `dow==4 & hour>=20` | `test_time_features_consistency` ; comptage : 21 065 flags |
| 3 | `features/fx_features.py` (`_time_features`) | `to_period("M")` sur index tz-aware ⇒ warning (perte de tz implicite) | `tz_localize(None)` avant `to_period` | pytest sans warning |
| 4 | `tests/test_features.py` | boucle morte `sel` ; assertion conditionnelle `share[np.nan] if ... else True` (toujours vraie) ; `assert x is not None` conditionnel | code supprimé / remplacé par `share.get(np.nan, 0) < 0.02` ; test simplifié | 53 passed |
| 5 | `tests/test_labels.py` | test « barre ambiguë » trop faible (`isna or ==0`) ; import `pytest` inutilisé ; semicolons | assert exact `== 0.0` après vérif `l1` non NaN ; imports triés | 53 passed |
| 6 | `tools/*.py` | imports `numpy` inutilisés, `int()` redondants, `datetime.now(timezone.utc)`, `noqa` inutiles | nettoyés | ruff 0 |

## Vérifications faites (pas des bugs)
- **Alignement 1h → 4h** : les buckets `floor("4h")` coïncident avec les ts 4h Dukascopy
  (00/04/08/12/16/20) ; `close_4h == close_1h` du dernier bar du bucket (diff max 0.0 sur
  19 281 barres EURUSD) → `h1_*` ne regarde pas le futur ; test `test_multiscale_matches_manual`.
- **Causalité** : après corrections, `test_no_lookahead_future_shock` et
  `test_no_lookahead_future_rows_removed` restent à Δ = 0 exact.
- **Purge/embargo** : `purge_last_train_pos(p,h) = p − h − 2` vérifié pour h ∈ {1,4,8,24}.

## Non corrigé — décisions / limites documentées
- sessions `sess_*`, `is_rollover` (21 h UTC) et `hours_from_week_open` : conventions UTC fixes,
  approximations (pas de DST par pays).
- `vol_z_1y` : `min_periods = volz_w//4` (fenêtre partielle en début d'échantillon).
- `strength*` = NaN pour XAU/XAG (pas de devise de base) — structurel, documenté.
- `cs_dispersion` recalculé deux fois dans `_cross_section` (coût négligeable).
- normalisation cross-section des features : laissée aux modèles (convention).
