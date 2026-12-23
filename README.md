# OROCHI — FX intraday (v2)

Laboratoire de trading systématique **IA** sur **FX + métaux** (25 instruments),
timeframes **1h et 4h**, horizon **intraday → swing court (1 h à 48 h)**.

- L'ancien projet (crypto v1) est archivé dans `archive/v1_crypto/`.
- **Roadmap** : `docs/ROADMAP.md`
- **Objectif et critères d'acceptation** : `docs/OBJECTIVE.md`
- **Conventions (données, features, labels, coûts)** : `docs/CONVENTIONS.md`
- **État d'avancement** : `docs/STATUS.md`
- Plan de travail détaillé (Hermes) : `C:/Users/User/.hermes/plans/2026-12-23_124150-orochi-fx.md`

## Structure

```
docs/        ROADMAP, OBJECTIVE, CONVENTIONS, STATUS, ORCHESTRATION
socle/       (M4) backtest, coûts, walk-forward, métriques, registre
features/    (M2) ~110 features causales 1h/4h
labels/      (M3) L1 / L3 / L5
approaches/  (M5-M7) a1_mhtn, a2_cgat, a3_ppo_pf
reports/     sorties JSON/MD par étape
registry/    trials.jsonl (chaîne SHA-256)
tests/       tests
tools/       téléchargement, QA, baselines, hold-out
data/        (hors git) panneaux parquet
archive/     v1_crypto (archive)
```

## Interpréteur

```
PY="C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe"
"$PY" -m pytest -q
```
