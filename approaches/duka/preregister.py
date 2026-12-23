"""Pré-enregistrement DUKA : écrit trials.jsonl AVANT toute évaluation.

Usage : "$PY" -m approaches.duka.preregister
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from socle.registry.trials import count_trials, load_chain, preregister, verify_chain

TRIALS = Path("approaches/duka/trials.jsonl")

BASE = {
    "horizons": [5, 21, 63, 126, 252], "score": "sign", "target_vol": 0.10,
    "vol_span": 63, "vol_min_periods": 42, "vol_floor": 0.04, "vol_cap": 0.80,
    "cov_window": 63, "scale_mode": "cov", "w_cap": 0.08, "gross_cap": 3.0,
    "band": 0.5, "band_nref": 50, "rebalance_every": 1, "hold_days": 10,
    "slippage_bps": 0.5, "spread_factor": 0.5,
}

PROTO = ("Panel duka_1d DEV 2003-05-04..2018-12-31 uniquement (holdout 2019+ jamais lu) ; "
         "nettoyage par barre (OHLC coherent, range<=50%, spread<=200bps, ask<=2%, saut<=20%, "
         "re-ancre apres 3 rejets) ; univers ecran DEV (n_valid>=500, invalid<=1%, spread median<=10bps, "
         "vol 4-40%) = 48 instruments + filtre causal quotidien (barre valide, >=253 barres, spread median "
         "glissant 252j<=10bps) ; cout = somme |dW| * (0.5*spread_bps_t + 0.5bps)/1e4, stress x2 ; "
         "pas de funding ; Sharpe x sqrt(252) ; DSR avec n_trials cumule projet.")


def entries() -> list[dict]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []

    def add(i: str, role: str, hypothese: str, params: dict, famille: str = "") -> None:
        out.append({
            "id": i, "phase": "prereg", "role": role, "famille": famille or role,
            "hypothese": hypothese, "features": params.get("features", "rendements 5/21/63/126/252 j, vol EWMA 63 j, spread"),
            "modele": "poids risque inverse vol, vol targeting 10%, bande 0.5/50, cap 8%, gross cap 3",
            "protocole": PROTO, "params": params, "metrique": "sharpe_net_dev", "seuil": 0.8,
            "holdout": "EXCLU: panel tronque ts<=2018-12-31", "date_utc": now,
        })

    add("DUKA-E01", "baseline_tsmom12", 
        "Baseline litterature : signe du rendement 252 j, meme risk overlay (vol cible 10%, cov 63j, cap 8%, bande 0.5/50), doit etre battue par le systeme multi-horizons ; attendu Sharpe net ~0.5-0.9.",
        {**BASE, "horizons": [252]})
    add("DUKA-E02", "baseline_ew_long",
        "Benchmark equal-weight long-only sur l'univers eligible (sans vol targeting) : reference passive, attendu Sharpe net ~0.3-0.6 avec maxDD eleve.",
        {**BASE, "protocol": "equal_weight", "target_vol": 0.0, "band": 0.0, "scale_mode": "equal"})
    add("DUKA-E03", "candidat_principal",
        "V1 : moyenne des signes 5/21/63/126/252 j + vol targeting 10% (cov EWMA 63j), cap 8%, bande 0.5/50 -> Sharpe net >= 0.8, maxDD<0.25, turnover<=0.15/j, tient a couts x2.",
        {**BASE}, famille="V1_multihorizon_sign")
    add("DUKA-E04", "variante",
        "V2 : score z-score continu (rendements standardises par vol, bornes +/-2) : capte l'intensite de la tendance, attendu Sharpe proche ou > V1, turnover legerement superieur.",
        {**BASE, "score": "z"}, famille="V2_multihorizon_zscore")
    add("DUKA-E05", "variante",
        "V3 : stop-loss 21 j (position annulee si move adverse >10%) : doit reduire les queues et le maxDD (2015 SNB, retournements) au prix d'un peu de Sharpe.",
        {**BASE, "stop": {"horizon": 21, "threshold": 0.10}}, famille="V3_stop_loss")
    add("DUKA-E06", "variante",
        "V4 : signe centre transverse (dollar-neutre par date) : retire le beta long net des indices/FX, attendu Sharpe >= V1 et maxDD plus bas si le net long etait un vent de face.",
        {**BASE, "dollar_neutral": True}, famille="V4_dollar_neutral")
    add("DUKA-E07", "variante",
        "V5 : rebalancement hebdomadaire (toutes les 5 dates) + bande 0.5/50 : reduit le turnover et les couts, attendu Sharpe net >= V1 si le signal est lent.",
        {**BASE, "rebalance_every": 5}, famille="V5_weekly")
    add("DUKA-E08", "variante",
        "V6 : cible de vol 8% (au lieu de 10%) : echelle de risque plus basse, Sharpe inchange hors couts, maxDD mecaniquement reduit (~0.8x).",
        {**BASE, "target_vol": 0.08}, famille="V6_target_vol_8")

    for i, (role, hyp, p, fam) in enumerate([
        ("ablation_sans_vol_targeting",
         "Ablation : echelle constante = mediane de k_t de V1 (sans vol targeting temporel). Attendu : Sharpe net proche, maxDD plus haut, turnover peut varier.",
         {"scale_mode": "const", "k_const": "median_of_main"}, "A9_no_vol_targeting"),
        ("ablation_sans_correlations",
         "Ablation : k_t diagonal (ignore les correlations). Attendu : echelle plus haute en stress (correlations elevees), maxDD degrade.",
         {"scale_mode": "diag"}, "A10_no_corr_scaling"),
        ("ablation_sans_cap_instrument",
         "Ablation : sans plafond par instrument (w_cap off). Attendu : poids enormes sur FX basse vol (EURCHF/USDDKK), risque de concentration.",
         {"w_cap": 10.0}, "A11_no_wcap"),
        ("ablation_sans_bande",
         "Ablation : bande de non-trading 0 (rebalancement quotidien complet). Attendu : turnover x3-10, Sharpe net degrade par les couts.",
         {"band": 0.0}, "A12_no_band"),
        ("ablation_sans_252",
         "Ablation : retire l'horizon 252 j ({5,21,63,126}). Attendu : perte du signal lent, Sharpe degrade.",
         {"horizons": [5, 21, 63, 126]}, "A13_drop_252"),
        ("ablation_sans_63",
         "Ablation : retire l'horizon 63 j ({5,21,126,252}). Attendu : effet faible si les horizons redondants.",
         {"horizons": [5, 21, 126, 252]}, "A14_drop_63"),
        ("ablation_lents",
         "Ablation : horizons lents seuls {63,126,252}. Attendu : turnover plus bas, Sharpe proche.",
         {"horizons": [63, 126, 252]}, "A15_slow_only"),
        ("ablation_courts",
         "Ablation : horizons courts seuls {5,21}. Attendu : bruit et turnover, Sharpe faible.",
         {"horizons": [5, 21]}, "A16_short_only"),
        ("ablation_avec_1j",
         "Ablation : ajoute l'horizon 1 j ({1,5,21,63,126,252}). Attendu : plus de turnover/bruit, Sharpe <= V1.",
         {"horizons": [1, 5, 21, 63, 126, 252]}, "A17_incl_1d"),
    ], start=9):
        add(f"DUKA-E{i:02d}", role, hyp, {**BASE, **p}, famille=fam)

    grid = []
    for score in ("sign", "z"):
        for band in (0.0, 0.5, 1.0):
            for reb in (1, 5):
                grid.append({**BASE, "score": score, "band": band, "rebalance_every": reb})
    add("DUKA-E18", "nested",
        "Nested walk-forward dans DEV (train 756 / test 252 / embargo 5) : selection par Sharpe net sur train parmi 12 configs (score x bande x frequence), appliquee au test ; mesure le cout honnete de la selection d'hyperparametres.",
        {"protocol": "nested", "grid": grid, "train": 756, "test": 252, "embargo": 5},
        famille="V7_nested")
    return out


def main() -> int:
    if TRIALS.exists():
        n = count_trials(TRIALS)
        if n:
            print(f"trials.jsonl existe deja ({n} essais) — rien a faire. chain ok={verify_chain(TRIALS)}")
            return 0
    for e in entries():
        h = preregister(TRIALS, e)
        print(f"{e['id']} -> {h[:12]}")
    print("n_trials DUKA =", count_trials(TRIALS), "chain ok =", verify_chain(TRIALS),
          "last =", load_chain(TRIALS)["last_hash"][:12])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
