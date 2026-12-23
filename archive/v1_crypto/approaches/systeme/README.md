# Système composite — régime + gating/MoE + overlay de risque

**Idée** : les approches v0 battent `tsmom_30` en Sharpe brut mais meurent sur le maxDD
(0.45–0.73) et les coûts ×2. On construit un système multi-experts dollar-neutre où un
détecteur de régime causal route l'allocation entre experts, et où un overlay de risque
(vol target, throttle de drawdown, plafond |w_i|, lissage) traite le risque.

**Protocole (juge OROCHI inchangé)** : `crypto_1d` + `funding_1d` tronqués ≤ 2026-05-31
(hold-out jamais lu) ; top 50 quote_volume médian 30 j, hist ≥ 30 j ; coûts 5+1 bps +
funding ; walk-forward purgé 365/90/7 (OOS 2086 j) ; 36 essais pré-enregistrés dans
`trials.jsonl` (chaîne SHA-256) avant évaluation.

**Briques (`src/`)** : `experts.py` (momentum sign ret30, carry funding 7 j lag 1 quintiles
20 % ≡ A2-E08, reversal −sign ret5, méta-filtre A4 LGBM p>0.55) ; `regime.py` (HMM gaussien
2 états, EM maison, fit train seul, filtre forward ; seuils vol 20 j vs médiane 365 j ×
tendance 20 j) ; `gating.py` (gates = Sharpe net positif par état sur train, shrink 0.3) ;
`overlay.py` (vol target 25 %, throttle DD 8/16 %, cap |w_i| 0.05, lissage 0.4) ;
`evaluate.py`/`system.py`/`run.py`/`diagnose.py` (juge S0 + critères OBJECTIVE v2).

**Résultat** : meilleur candidat **SYS-E32** (momentum 0.20 / carry 0.80 + overlay, sans
régime) : Sharpe 1.584, t 3.79, DSR 0.951 (n=36) / 0.909 (n cumulé 83), maxDD 0.201, ×2 1.433,
turnover 0.110, 3/3 sous-périodes positives. Gated seuils-4 (E24/E35) : 1.46–1.48, sous-périodes
plus équilibrées. **Verdict : NO-GO** au sens OBJECTIVE (DSR cumulé 0.909 < 0.95) ; tous les
autres seuils passent.

**Repro** : `"$PY" -m pytest approaches/systeme/tests -q` ; `"$PY" -m approaches.systeme.run --out reports/SYS.json` ;
`"$PY" -m approaches.systeme.diagnose`.
