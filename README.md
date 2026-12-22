# OROCHI

Laboratoire de trading crypto-perps : socle commun (donnees Binance + Dukascopy,
backtest panel, couts, walk-forward purge, metriques DSR/PBO, baselines, registre
d'essais hashe) puis 9 approches construites en parallele (git worktrees + sous-agents).

- Plan d'execution : `C:/Users/User/.hermes/plans/2026-12-22_004102-orochi.md`
- Phase 1 (socle) : `socle/`, `tools/`, `tests/`
- Phase 2 (approches) : `approaches/a1_classeur/` ... `approaches/a9_lecteur/`
- Verdicts : `reports/`

Interpreteur : `C:/Users/User/AppData/Local/hermes/tools/python-3.14.9+20261021-win32-x64/python.exe`
Depuis `D:/OROCHI` : `python -m pytest tests -q` (les tests reseau sont marques `network`).
