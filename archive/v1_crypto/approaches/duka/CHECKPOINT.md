# DUKA — CHECKPOINT (final)

## État : terminé — **NO-GO** (non concluant)

## Ce qui a été fait
1. **LIT.md** — 10 références (MOP 2012, Hurst-Ooi-Pedersen 2017, Baltas-Kosowski,
   Fung-Hsieh, Asness et al. 2013, carry FX Lustig/Menkhoff/Brunnermeier, vol targeting
   Moreira-Muir/Barroso-Santa-Clara/Harvey et al., coûts + DSR) ; diagnostic A3 crypto
   (brut 1,02 / net 0,55) → panel multi-actifs à coûts 5-20× plus bas.
2. **Données / univers** — DEV seul (ts ≤ 2018-12-31). Nettoyage causal des barres
   (prints corrompus USDZAR 2003, sentinelle 1.2738 le 2010-10-01, spreads négatifs
   ITA/EUS/ESP). Écran coût/qualité : 48 instruments sur 77 (36 FX, 9 indices, XAU,
   LIGHT, BRENT ; 0 obligation). Moyenne 29,8 actifs/jour.
3. **Coûts pré-enregistrés** — Σ|Δw|·(0,5·spread_bps_t + 0,5 bp)/10⁴, stress ×2.
4. **Essais** — 23 essais pré-enregistrés (`trials.jsonl`, chaîne valide) :
   baselines E01-E02, V1-E03 (candidat), variantes E04-E08, ablations E09-E17,
   nested E18 (12 configs, WF 756/252/5), batch 2-3 E19-E23 (non-FX, weekday, XSMOM,
   slow monthly, best-case non-FX). n_trials total = 115 + 23 = **138**.
5. **Code** — `src/{data,signals,portfolio,costs,backtest,evaluate,experiments}.py`,
   `run.py`, `preregister*.py`, 16 tests verts (`pytest`), reproductible en ~23 s.
6. **Résultats clés** (DEV, net, 5400 dates) :
   - E03 V1 : Sharpe −0,482, t −2,23, DSR 0,000, DD 0,557, ×2 −0,852, turn 0,404.
   - E01 TSMOM 12 m : −0,115 (brut −0,005) ; E02 equal-weight : 0,132 (brut 0,337).
   - Meilleures variantes : E07 hebdo −0,333 ; E22 slow mensuel +0,085 ;
     E21 XSMOM +0,088 ; **E23 non-FX slow mensuel +0,338** (brut 0,348, DSR 0,142,
     DD 0,068, turn 0,004, vol réalisée 2,4 %, 18,5 % total sur 15,6 ans).
   - Ablations : horizons 5/21 j négatifs (E16 −0,878, brut −0,244) ; vol targeting
     sans effet sur le Sharpe (E09 −0,432) ; cap utile (E11 −0,632) ; bande seule
     insuffisante (E12 −0,521).
   - Nested E18 : −0,254, 1/3 sous-périodes.
   - PBO 0,000 (matrice dominée par des variantes en échec — non probant).
7. **Verdict** : **NO-GO**. Aucun seuil OBJECTIVE atteint ; DSR(138) exige ~0,95-1,0
   et le meilleur cas est 0,338. Raison principale : univers low-cost dominé par les FX
   (75 %), sans taux/commodités, où le trend 2003-2018 est ~0 brut ; coûts du turnover
   multi-horizons (2,6 %/an) et reversal court terme.

## Décision
Chantier déclaré **non concluant** ; pas de candidat à ouvrir sur le hold-out 2019-2026
(intact). Briques réutilisables : trend lent non-FX (E23), reversal court terme brut,
discipline bande mensuelle/vol EWMA.

## Fichiers
- `approaches/duka/{LIT.md,PREREGISTRATION.md,README.md,REPORT.md,CHECKPOINT.md}`
- `approaches/duka/{run.py,preregister.py,preregister_batch2.py,preregister_batch3.py}`
- `approaches/duka/src/*.py`, `approaches/duka/tests/*.py`, `approaches/duka/trials.jsonl`
- `reports/DUKA.json`, `reports/DUKA.md`
