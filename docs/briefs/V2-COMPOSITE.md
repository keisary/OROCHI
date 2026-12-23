# OROCHI v2 — brief du chantier « Système composite » (régime + gating / H-MoE)

Lis `D:/OROCHI/docs/OBJECTIVE.md` (objectif + critères d'acceptation + règles de décision),
`docs/briefs/COMMON.md` (le juge, inchangé), puis `docs/briefs/V2-DEEP.md` (règles deep).

## Mission
Construire le **système composite** : une architecture multi-modèles où chaque brique sert à
quelque chose et compense les défauts des autres — plutôt qu'un modèle unique.
Briques à disposition (v0, déjà dans le dépôt) :
- signaux de base du socle : `socle/baselines/rules.py` (`tsmom`, `reversal`, `carry`, `equal_weight`) ;
- approches v0 : `approaches/a1_classeur`, `a2_porteur`, `a4_filtre`, `a6_joueur` (signaux, poids,
  principes), `a3_trend`, `a8_oeil`, `a9_lecteur`, `a5_monde`, `a7_reseau` (briques réutilisables) ;
- ce que v0 a montré : 4 approches battent tsmom_30 (0.741) en Sharpe brut mais toutes meurent
  sur maxDD (0.45–0.73) et coûts ×2 → le composite doit apporter **la gestion du risque**
  (vol targeting, cap de drawdown, plafond de concentration) ET la **sélection conditionnelle**
  des experts (par régime).

## Pistes (à trancher par la littérature)
1. **Détecteur de régime causal** : HMM gaussien 2–3 états sur rendements/vol (fit sur train
   seul, `hmmlearn` ou implémentation maison EM), ou seuils vol/tendance (ex. vol30 vs médiane
   365 j, trend = somme 20 j), ou change-point detection. Évaluer : persistance des régimes,
   prédictivité sur la vol future, pas de look-ahead.
2. **Gating / MoE** : poids d'allocation aux experts (momentum, carry, reversal, méta-filtre)
   fonction du régime — variante H-MoE (hiérarchie : régime → expert → poids par actif).
   Cf. littérature : regime-switching models, mixture of experts (Jacobs 1991), gating networks,
   HMM-based trading (Nystrup et al.), ensemble learning (Meta-labeling, López de Prado).
3. **Méta-allocateur** : combinaison des signaux par date (moyenne, risk parity, IC-weighted,
   ou modèle appris sur train uniquement).
4. **Overlay de risque obligatoire** : vol target annuelle (ex. 30 %), cap de drawdown
   (réduction d'exposition), plafond |w_i|, turnover control.
5. **Ablations** : chaque brique apporte-t-elle ? (sans régime, sans overlay, sans expert X).
6. Essais pré-enregistrés (`trials.jsonl`) AVANT évaluation ; ≥ 3 seeds/variantes ;
   nested tuning DANS le train ; DEV ≤ 2026-05-31 (hold-out jamais lu).

## Livrables
- `approaches/systeme/{src,tests,run.py,README.md,REPORT.md,trials.jsonl,CHECKPOINT.md}`,
  `reports/SYS.json`, `reports/SYS.md`.
- Verdict contre les critères d'OBJECTIVE.md. Si un candidat passe tout → le dire clairement.
- Budget : ≤ 40 essais pré-enregistrés ou 2 jours. 429 → attendre 5 min → relancer.
