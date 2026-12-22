# OROCHI — règles communes aux 9 approches (à lire AVANT ton brief A<N>.md)

## Lieux
- Dépôt principal : `D:/OROCHI` (branche `main`) — LECTURE SEULE pour toi.
- Ton worktree : `D:/OROCHI/.worktrees/<aN>` (branche `approach/<aN>`) — ton seul territoire d'écriture.
- Données partagées (lecture) : `D:/OROCHI/data/panels/`
  - `crypto_1d.parquet` : 517 perps USDT-M, 2019-09-08 → 2026-12-22.
    Colonnes : `ts, symbol, open, high, low, close, volume, quote_volume, trades, taker_buy_base, taker_buy_quote, funding`.
    ⚠ La dernière date (2026-12-22) est une barre en cours → à exclure des évaluations.
  - `funding_1d.parquet` : `ts, symbol, funding_rate` (somme des 3 fixings 8 h par jour).
  - `duka_1d.parquet` : 93 instruments Dukascopy (FX, indices, métaux ; 2003→2026-12-18).
  Lire : `from socle.data.store import PanelStore; PanelStore("D:/OROCHI/data").read_panel("crypto_1d")`
  (toujours le chemin ABSOLU : ton worktree n'a pas de dossier data/).
- Interpréteurs :
  - `PY` (défaut : sklearn, lightgbm, pytest) = `C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe`
  - `PY313` (torch CUDA, sklearn, pytest) = `C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe`
- Dans chaque commande terminal (bash MSYS) : `cd /d/OROCHI/.worktrees/<aN> && <commande>`

## Allowlist (fichiers que tu peux écrire)
- `approaches/<aN>/**`
- `reports/<AN>.md`, `reports/<AN>.json` (dans TON worktree)
- (A8 seulement) `D:/OROCHI/data/intraday_a8/**` pour les données intraday téléchargées.
INTERDITS : `socle/**`, `docs/**`, `tools/**`, `pyproject.toml`, `README.md`, autres worktrees,
changement de branche, `git push/merge/rebase`, `git worktree`, installations.
Besoin de changer le socle ? Écris `approaches/<aN>/SOCLE_REQUEST.md` et continue sans.

## Git
- Commits atomiques sur TA branche `approach/<aN>` : message `AN: <étape> — <chiffre clé>`.
  Ex : `git add -A && git commit -m "A1: features momentum+funding — 38 features"`.
- Ne touche JAMAIS `main`. Avant de finir : `git status --short` doit être vide (tout commité).

## Pré-enregistrement (obligatoire)
- Avant tout run évalué :
  ```python
  from socle.registry.trials import preregister
  preregister("approaches/<aN>/trials.jsonl", {
      "id": "A1-E01", "hypothese": "...", "features": "...", "modele": "...",
      "metrique": "sharpe_net_oos", "seuil": 0.8, "date_utc": "2026-12-22T..."})
  ```
- Chaque essai (échec inclus) = une entrée. `n_trials = count_trials("approaches/<aN>/trials.jsonl")`.
- Le verdict dans REPORT.md doit citer n_trials.

## Période de développement (hold-out exclu) — RÈGLE ABSOLUE
- Développement : `ts <= 2026-05-31` (UTC). Tronque le panel dès le départ :
  `panel = panel[panel["ts"] <= pd.Timestamp("2026-05-31", tz="UTC")]`.
- Hold-out `2026-06-01 → 2026-12-21` : INTERDIT (aucune feature, aucun label, aucune
  évaluation ne doit lire ces dates ; l'orchestrateur l'ouvrira en Phase 3, une seule fois).
- Un chiffre `> 2026-05-31` dans REPORT.md = évaluation à refaire.

## Le juge (identique pour tous)
- **Univers** : top 50 par volume quote médian 30 j (règle de `tools/run_baselines.py` →
  `eligibility` : rolling(30).median() de quote_volume, rank<=50, historique>=30 j, puis
  poids renormalisés |w|=1 chaque jour). Reproduis cette règle dans ton code.
- **Coûts** : taker 5 bps + slippage 1 bp sur le turnover (`socle.backtest.costs.CostModel`),
  funding journalier facturé aux poids (`funding_daily`).
- **Walk-forward purgé** : train 365 / test 90 / embargo 7
  (`socle.backtest.walkforward.purged_splits`) ; OOS = union des fenêtres test.
- **Métriques** : `socle.backtest.metrics.summarize_metrics(returns_oos, weights_oos, n_trials)`.
- **Seuils de survie** : Sharpe net OOS ≥ 0.8 ; t ≥ 2 ; DSR ≥ 0.95 ; maxDD < 0.25 ;
  Sharpe tient à coûts ×2 ; bat `tsmom_30` (Sharpe 0.74, t 1.77 ; S0 dev 2019-09-08→2026-05-31) et `random_5_5` (−0.24).
- **Hold-out final 2026-06-01 → 2026-12-21 : NE PAS y toucher** (l'orchestrateur l'ouvrira).
- S0 de référence : `reports/S0-baselines.md` (présent dans ton worktree).

## Livrables (Definition of Done)
1. `approaches/<aN>/README.md` — 15-25 lignes : idée, protocole, features, modèle.
2. `approaches/<aN>/trials.jsonl` — ≥ 1 entrée pré-enregistrée avant le run final.
3. `approaches/<aN>/src/*.py` — implémentation (fonctions pures + tests).
4. `approaches/<aN>/tests/test_*.py` — ≥ 5 tests dont 1 test « pas de look-ahead »
   (décaler les features d'1 bar change la prédiction / les poids).
5. `approaches/<aN>/run.py` — reproductible : `"$PY" -m approaches.<aN>.run --out reports/<AN>.json`
   (ou `"$PY" approaches/<aN>/run.py`). Écrit `reports/<AN>.json` :
   `{"approach":"A<N>","verdict":"GO|NO-GO","n_trials":n,"sharpe_oos":x,"t":x,"dsr":x,
     "max_dd":x,"sharpe_x2":x,"turnover":x,"notes":"..."}`
6. `approaches/<aN>/REPORT.md` — ≤ 150 lignes : hypothèse, protocole, chiffres, verdict
   (GO si et seulement si TOUS les seuils passent), « 3 raisons de ne pas croire ».
7. `git status --short` vide (tout commité sur ta branche).
