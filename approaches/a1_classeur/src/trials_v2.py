"""Definition canonique des essais v2 (A1) — pre-enregistres dans trials.jsonl.

Chaque essai = {id, name, role, cfg, hypothese, features, modele, label, poids}.
``cfg`` est la config machine (JSON-able) qui EST pre-enregistree ; run.py verifie
l'egalite cfg codee == cfg pre-enregistree avant d'evaluer.

Nomenclature :
  - feat_set ``v2`` : 74 features = 35 brutes + 35 rangs cross-sectionnels + 4 regime
  - port : PortSpec(...) ; ``rank`` = poids lineaires en rang (|w|=1, $neutre)
"""

from __future__ import annotations

# ----------------------------------------------------------------------------- ports
P_RANK_R1 = dict(mode="rank", rebalance=1, alpha=1.0, band=0.0, cap=0.05, vol_target=None,
                 vol_lookback=20, vol_min_obs=10, k_max=1.0, beta_neutral=False, min_names=4,
                 smooth=1)
P_RANK_R5 = dict(P_RANK_R1, rebalance=5)
P_RANK_R5_VOL25 = dict(P_RANK_R5, vol_target=0.25)
P_RANK_R5_VOL25_BETA = dict(P_RANK_R5_VOL25, beta_neutral=True)
P_DECILE_R5 = dict(P_RANK_R5, mode="decile")
P_RANK_R5_SMOOTH3 = dict(P_RANK_R5, smooth=3)

FEATURES_V2 = ("74 features causales : 35 brutes (momentum 1/3/7/14/21/30/60/90, mom ajuste vol, "
               "ret_7-1, vol 7/30/60, vol_ratio, range, skew_30, maxret_30, dd_30, high_180, "
               "idio_vol_30, beta_btc, log_qv, qv_z30, taker_buy_ratio(+7), log_trades, "
               "trade_size, amihud, fund_mean_7/30, fund_z_7, fund_prev, fund_std_30, age) + "
               "35 rangs cross-sectionnels par date + 4 regime (btc_ret_30, btc_vol_30, cs_disp, "
               "cs_fund_mean)")

_LGBM_H7 = ("LightGBM regressor 300 arbres, lr 0.03, leaves 15, min_child 100, subsample 0.8, "
            "colsample 0.6, lambda 1, seed 42, n_jobs 1 ; cible = rang pct de fwd_ret_7")

TRIALS_V2: list[dict] = [
    # ------------------------------------------------------------------ batch 1 : leviers
    {
        "id": "A1-E05", "name": "v2feat_lgbm_h7_rank_R1", "role": "secondary",
        "cfg": {"model": "lgbm", "feat_set": "v2", "h": 7, "net_label": False, "seeds": [42],
                "params": {"num_leaves": 15}, "port": P_RANK_R1},
        "hypothese": "Features v2 (rangs cross-sectionnels, momentum ajuste vol, residuel, "
                     "illiquidite, queue) + poids lineaires en rang (44 noms, plafond 0.05) donnent "
                     "un Sharpe net OOS superieur a v0 (E02 0.122 / E03 0.992) a rebalance quotidien.",
        "features": FEATURES_V2, "modele": _LGBM_H7,
        "label": "fwd_ret_7, rang pct cross-sectionnel par date (univers eligible)",
        "poids": "w proportionnel au rang (r-0.5), dollar-neutre, |w|_1=1, plafond |w_i|<=0.05, R=1",
    },
    {
        "id": "A1-E06", "name": "v2feat_lgbm_h7_rank_R5", "role": "secondary",
        "cfg": {"model": "lgbm", "feat_set": "v2", "h": 7, "net_label": False, "seeds": [42],
                "params": {"num_leaves": 15}, "port": P_RANK_R5},
        "hypothese": "Rebalancer tous les 5 jours (au lieu de chaque jour) coupe le turnover et les "
                     "frais d'environ 4-5x sans degrader le signal (label h=7) : Sharpe net > E05.",
        "features": FEATURES_V2, "modele": "LightGBM (memes hyperparametres que A1-E05)",
        "label": "fwd_ret_7, rang pct cross-sectionnel par date",
        "poids": "poids rang identiques E05, mais rebalance tous les 5 jours (R=5)",
    },
    {
        "id": "A1-E07", "name": "v2feat_lgbm_h7_rank_R5_vol25", "role": "primary",
        "cfg": {"model": "lgbm", "feat_set": "v2", "h": 7, "net_label": False, "seeds": [42],
                "params": {"num_leaves": 15}, "port": P_RANK_R5_VOL25},
        "hypothese": "Vol targeting 25% annualise (k_t = clip(0.25/vol_trailee_20j, 0, 1.0)) sur E06 "
                     "reduit le maxDD sous 0.25 (vol cible ~ 0.25-0.30 x 0.46) et ameliore le "
                     "Sharpe net (vol clustering crypto, Daniel-Moskowitz 2016).",
        "features": FEATURES_V2, "modele": "LightGBM (memes hyperparametres que A1-E05)",
        "label": "fwd_ret_7, rang pct cross-sectionnel par date",
        "poids": "E06 (R=5, rang) x facteur de vol targeting 25% (k_t <= 1.0)",
    },
    {
        "id": "A1-E08", "name": "v2feat_lgbm_h7_rank_R5_vol25_beta", "role": "secondary",
        "cfg": {"model": "lgbm", "feat_set": "v2", "h": 7, "net_label": False, "seeds": [42],
                "params": {"num_leaves": 15}, "port": P_RANK_R5_VOL25_BETA},
        "hypothese": "Ablation hedge beta BTC sur E07 : w_BTC <- w_BTC - beta_p (beta roulant 30 j), "
                     "|w|_1=1. Le diagnostic v0 mesure un beta realise ~0 (0.002) : le hedge devrait "
                     "etre neutre ou legerement negatif -> a retirer si ce n'est pas utile.",
        "features": FEATURES_V2, "modele": "LightGBM (memes hyperparametres que A1-E05)",
        "label": "fwd_ret_7, rang pct cross-sectionnel par date",
        "poids": "E07 + hedge beta BTC (w_BTC <- w_BTC - beta_p), |w|_1=1",
    },
]
