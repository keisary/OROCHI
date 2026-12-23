# OROCHI — suivi paper forward (après hold-out)

Contexte : le hold-out crypto a été consommé le 2026-12-23 (A2-E38 : NON CONFIRMÉ, Sharpe 0,15).
La seule validation hors-échantillon encore possible est le **futur** qui s'accumule.

## Dispositif
- `tools/paper_tracker.py` : à chaque exécution, calcule la performance **nette** des candidats
  pré-enregistrés sur les jours `>= 2026-12-22` (premier jour après le hold-out) :
  - `TSMOM30` — baseline momentum 30 j du socle (`socle/baselines/rules.py`) ;
  - `A2_E38` — carry de funding (paramètres figés de `approaches/a2_porteur/trials.jsonl`).
- Sortie : `data/paper/forward.json` (`n_forward_days`, par candidat : `n_days`, `sharpe`,
  `total_return`, `mean_bps`).
- Aucun ordre réel : paper only.

## Pré-requis / cadence
- Rafraîchir `data/panels/crypto_1d.parquet` avec les nouveaux jours (relancer
  `tools/fetch_binance.py --fresh`, ~6 min) avant chaque exécution.
- Cadence conseillée : quotidienne ou hebdomadaire.
- ⚠ La barre du jour même est partielle (le panel s'arrête à la date de téléchargement) :
  ignorer le dernier jour affiché tant que le lendemain n'est pas dans le panel.

## Lecture (pré-enregistré)
- Un premier verdict forward n'a de sens qu'après ≥ 60–90 jours.
- Critères d'acceptation : identiques à `docs/OBJECTIVE.md` (Sharpe net ≥ 0.8, t ≥ 2,
  DSR ≥ 0.95, maxDD < 0.25, ×2 ≥ 0.8, ≥ 3 variantes, ≥ 2/3 sous-périodes, turnover ≤ 1/j).
- Si un candidat passe : étape suivante = paper trading via exchange (ordres réels petits) —
  hors périmètre de ce dépôt.
