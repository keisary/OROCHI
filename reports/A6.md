# A6 — Le Joueur : rapport final (verdict NO-GO)

## Hypothèse
Un agent PPO apprend une politique de poids cibles market-neutral sur le top-50 perps
(état = 9 features cross-section + poids courants, récompense = rendement net de coûts
et de funding, aversion au risque 1) et battre `tsmom_30` (Sharpe dev 0.741 / t 1.77)
en OOS net, en passant tous les seuils COMMON.

## Protocole (pré-enregistré, `trials.jsonl`, `n_trials = 2`, chaîne vérifiée)
- Données : `PanelStore("D:/OROCHI/data")` → `crypto_1d` + `funding_1d` (fusion),
  tronqués à `ts <= 2026-05-31` (DEV). Dataset : T = 2458 dates, N = 321 symboles
  (dont ~44 éligibles/jour en moyenne), F = 9 features.
- Univers : top 50 par volume quote médian 30 j, historique ≥ 30 j (règle S0).
- Features (z-score cross-sectionnel par date, bornées ±5, 0 hors univers) :
  ret1, ret3, ret7, ret30, vol7, vol30 (log), funding_z, taker_z (taker_buy_base/volume),
  qv_z (log1p quote volume).
- Modèle : PPO maison (torch). Encodeur MLP par actif (9→24, tanh) + tête acteur →
  `tanh` → poids dollar-neutres |w|₁ = 1 (masqués sur l'univers) ; α de persistance
  (init 2.0) ; critique pooling (moyenne, écart-type) ; σ appris.
  Hyperparamètres E01 : 40 itérations, lr 3e-3, clip 0.2, γ 0.99, GAE 0.95, 4 epochs PPO,
  reward scale 100, risk aversion 1.0.
- Walk-forward purgé 365/90/7 (24 folds) ; par fold : 3 seeds entraînés séparément,
  politique de poids = moyenne des poids déterministes des 3 agents, renormalisée |w|=1 ;
  OOS = union des fenêtres test (2085 j, 2020-09-14 → 2026-05-30) ; coûts 6 bps sur le
  turnover + funding ; `summarize_metrics(..., n_trials=2)`.

## Essais pré-enregistrés

| essai | config | Sharpe OOS | t | DSR | maxDD | Sharpe ×2 | turnover | total return | verdict |
|---|---|---|---|---|---|---|---|---|---|
| A6-E01 | défaut (init_alpha 2.0, lr 3e-3) | 0.798 | 1.91 | 0.918 | 0.612 | 0.262 | 0.632 | 1.683 | NO-GO |
| A6-E02 | init_alpha 0.5, lr 0.01, σ annealed → −2.3 | 0.537 | 1.28 | 0.776 | 0.509 | −0.133 | 0.816 | 0.847 | NO-GO |

Références dev (S0, même OOS) : `tsmom_30` Sharpe 0.741 / t 1.77 ; `random_5_5` −0.239.

## Verdict : NO-GO
E01 (meilleur) : bat `tsmom_30` (0.798 > 0.741) et `random_5_5`, mais **échoue** sur
`Sharpe ≥ 0.8` (0.798), `t ≥ 2` (1.91), `DSR ≥ 0.95` (0.918), `maxDD < 0.25` (0.612),
`Sharpe ×2 ≥ 0.8` (0.262). E02 échoue également. → NO-GO (n_trials = 2).

## 3 raisons de ne pas croire
1. **Fragile aux coûts** : ×2 coûts → Sharpe 0.26 (le turnover 0.63/j mange l'edge) ;
   le Sharpe net 0.798 est juste sous le seuil — un simple changement de conventions
   (funding f_{t+1}, slippage supérieur) le fait basculer.
2. **MaxDD 0.61** : la politique apprend à être agressive (aucune contrainte de risque
   explicite hors pénalité quadratique d'ordre 2, insuffisante) ; la dispersion entre
   seeds par fold est forte (Sharpe train par seed de −3 à +3), l'ensemble à 3 seeds
   réduit mais n'élimine pas cette variance.
3. **Un seul réglage dev testé, 24 folds d'entraînement indépendants** : 40 itérations
   PPO par fold sur 365 jours seulement ; risque de sur-apprentissage au fold (Sharpe
   train 0.9–2.6) et de non-stationnarité. Le résultat 0.798 est prometteur mais non
   significatif (t 1.91, DSR 0.918 < 0.95 avec n_trials=2).

## Note de provenance
Le builder subagent A6 a été interrompu par une coupure de facturation du provider
(`HTTP 403 Insufficient balance`, 03:01 UTC) après avoir écrit `src/` (data, env, model,
ppo, walkforward). L'orchestrateur a complété : tests (8 verts, dont no-lookahead panel
réel), `run.py`, pré-enregistrement A6-E01/E02 et le run complet (24 folds × 3 seeds ×
2 essais, 2430 s + 2447 s sur GTX 1660 Ti). Aucun paramètre n'a été choisi après avoir vu
les résultats OOS.

## Repro
```
cd /d/OROCHI/.worktrees/a6_joueur      # ou la branche mergée
PY313="C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe"
"$PY313" -m pytest approaches/a6_joueur/tests -q            # 8 passed
"$PY313" -m approaches.a6_joueur.run --out reports/A6.json  # ~80 min CUDA (2 essais)
```
Sorties : `reports/A6.json`, `approaches/a6_joueur/results/a6_results.json`,
`approaches/a6_joueur/trials.jsonl`.
