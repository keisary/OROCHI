"""Validation du monde synthetique A5 : faits stylises + test TSTR.

Protocole E01 (pre-enregistre) :
- fenetre d'entrainement : 2023-01-01 -> 2023-12-31 (365 j, matrice dense 30 actifs) ;
- fenetre de test : 2024-01-01 -> 2024-06-30 (rendements reels, memes 30 actifs) ;
- candidats : DDPM leger conditionnel (PCA + normalisation de volatilite par fenetre),
  WGAN-GP conditionnel, bootstrap par blocs conditionne par regime (repli) ;
- faits stylises : kurtosis, ACF(|r|) lags 1-3, correlation croisee moyenne, ecart-type ;
- TSTR : HistGradientBoosting sur 30 actifs synthetiques -> test reel vs TRTR (train reel
  -> test reel), metrique = IC cross-sectionnel moyen (Spearman par date) ;
- selection : premier de [DDPM, WGAN] qui passe tous les seuils, sinon bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import generator as G
from .data import WINDOW, build_windows
from .features import build_dataset, daily_ic
from .trading import fit_model, predict_df

TRAIN_START = pd.Timestamp("2023-01-01", tz="UTC")
TRAIN_END = pd.Timestamp("2023-12-31", tz="UTC")
TEST_START = pd.Timestamp("2024-01-01", tz="UTC")
TEST_END = pd.Timestamp("2024-06-30", tz="UTC")
N_BLOCKS = 100
N_PER_REGIME = 200
DDPM_STEPS = 1500
DDPM_COMPONENTS = 64
DDPM_N_STEPS = 50
WGAN_STEPS = 150
WGAN_N_CRITIC = 2

# seuils de selection pre-enregistres (E01)
THRESH = {
    "kurt_ratio_min": 0.50,
    "acf1_abs_diff_max": 0.10,
    "acf1_rel_tol": 0.50,
    "xcorr_abs_diff_max": 0.10,
    "std_ratio_min": 0.50,
    "std_ratio_max": 2.00,
    "tstr_ic_min": 0.0,
    "tstr_vs_trtr_min": 0.25,
}


def _real_windows(rets_dense: pd.DataFrame, regimes: pd.DataFrame,
                  start: pd.Timestamp, end: pd.Timestamp):
    X, y, starts = build_windows(rets_dense, regimes, window=WINDOW, end=end)
    if starts.size == 0:
        return X, y
    dates = rets_dense.index
    keep = np.array([dates[i] >= start for i in starts])
    return X[keep], y[keep]


def selection_checks(stats_gen: dict, stats_real: dict, tstr_ic: float, trtr_ic: float) -> dict:
    """Applique la regle de selection pre-enregistree E01."""
    kurt_ratio = stats_gen["kurt"] / max(stats_real["kurt"], 1e-9)
    acf1_diff = abs(stats_gen["acf_abs_1"] - stats_real["acf_abs_1"])
    acf1_tol = max(THRESH["acf1_abs_diff_max"], THRESH["acf1_rel_tol"] * abs(stats_real["acf_abs_1"]))
    xcorr_diff = abs(stats_gen["xcorr"] - stats_real["xcorr"])
    std_ratio = stats_gen["std"] / max(stats_real["std"], 1e-9)
    tstr_ok = (tstr_ic > THRESH["tstr_ic_min"]) and (
        trtr_ic <= 0 or tstr_ic >= THRESH["tstr_vs_trtr_min"] * trtr_ic)
    checks = {
        "kurt_ratio": float(kurt_ratio),
        "kurt_ok": bool(kurt_ratio >= THRESH["kurt_ratio_min"]),
        "acf1_diff": float(acf1_diff),
        "acf1_tol": float(acf1_tol),
        "acf1_ok": bool(acf1_diff <= acf1_tol),
        "xcorr_diff": float(xcorr_diff),
        "xcorr_ok": bool(xcorr_diff <= THRESH["xcorr_abs_diff_max"]),
        "std_ratio": float(std_ratio),
        "std_ok": bool(THRESH["std_ratio_min"] <= std_ratio <= THRESH["std_ratio_max"]),
        "tstr_ic": float(tstr_ic),
        "trtr_ic": float(trtr_ic),
        "tstr_ok": bool(tstr_ok),
    }
    checks["passed"] = bool(checks["kurt_ok"] and checks["acf1_ok"] and checks["xcorr_ok"]
                            and checks["std_ok"] and checks["tstr_ok"])
    return checks


def _train_eval_ic(train_df: pd.DataFrame, target_df: pd.DataFrame, seed: int = 0) -> dict:
    model = fit_model(train_df, seed=seed)
    pred = predict_df(model, target_df)
    tmp = target_df[["date", "symbol", "fwd_ret"]].copy()
    tmp["score"] = pred
    tmp = tmp.dropna(subset=["fwd_ret"])
    return daily_ic(tmp, score_col="score", target_col="fwd_ret")


def _tstr_from_world(syn_df: pd.DataFrame, train_ds: pd.DataFrame, test_ds: pd.DataFrame,
                     seed: int = 0) -> tuple[dict, dict]:
    syn_ds = build_dataset(syn_df, None, None)
    if len(syn_ds) > len(train_ds):
        syn_ds = syn_ds.sample(n=len(train_ds), replace=False, random_state=seed)
    tstr = _train_eval_ic(syn_ds, test_ds, seed=seed)
    return tstr, {"n_synthetic_rows": int(len(syn_ds)), "n_synthetic_days": int(len(syn_df))}


def run_validation(rets_dense: pd.DataFrame, funding_dense: pd.DataFrame,
                   regimes: pd.DataFrame, seed: int = 0,
                   train_start: pd.Timestamp = TRAIN_START, train_end: pd.Timestamp = TRAIN_END,
                   test_start: pd.Timestamp = TEST_START, test_end: pd.Timestamp = TEST_END,
                   run_wgan: bool = True) -> dict:
    """Execute E01 : DDPM + WGAN-GP + bootstrap, faits stylises + TSTR."""
    X, y = _real_windows(rets_dense, regimes, train_start, train_end)
    if len(X) < 30:
        raise ValueError(f"trop peu de fenetres reelles: {len(X)}")
    real_stats = G.stylized_stats_np(X)

    dates = rets_dense.index
    trade_train_dates = dates[(dates >= train_start) & (dates < train_end)]
    test_dates = dates[(dates >= test_start) & (dates <= test_end)]
    train_ds = build_dataset(rets_dense, None, trade_train_dates)
    test_ds = build_dataset(rets_dense, None, test_dates)
    trtr = _train_eval_ic(train_ds, test_ds, seed=seed)

    out = {
        "protocol": {
            "train_start": str(train_start.date()), "train_end": str(train_end.date()),
            "test_start": str(test_start.date()), "test_end": str(test_end.date()),
            "n_windows_train": int(len(X)), "regime_counts": [int((y == r).sum()) for r in range(4)],
            "window": int(X.shape[1]), "n_assets": int(X.shape[2]),
            "n_train_rows": int(len(train_ds)), "n_test_rows": int(len(test_ds)),
            "ddpm": {"steps": DDPM_STEPS, "n_components": DDPM_COMPONENTS,
                     "n_steps": DDPM_N_STEPS},
            "wgan": {"steps": WGAN_STEPS, "n_critic": WGAN_N_CRITIC},
            "n_blocks": N_BLOCKS, "n_per_regime": N_PER_REGIME,
        },
        "real_stats": real_stats,
        "trtr": trtr,
        "thresholds": THRESH,
    }

    boot = G.ConditionalBlockBootstrap(rets_dense, funding_dense, regimes, window=WINDOW,
                                       fit_end=train_end)
    # --- bootstrap (repli)
    b_windows = []
    rng_b = np.random.default_rng(seed + 7)
    for r in boot.available_regimes():
        for _ in range(N_PER_REGIME):
            w, _f = boot.sample_block(r, rng_b)
            b_windows.append(w)
    b_stats = G.stylized_stats_np(np.stack(b_windows))
    b_rets, _b_fund = boot.sample_world(N_BLOCKS, seed=seed)
    b_syn_df = pd.DataFrame(b_rets, columns=boot.columns)
    b_tstr, b_extra = _tstr_from_world(b_syn_df, train_ds, test_ds, seed)
    out["bootstrap"] = {
        "stats": b_stats, "tstr": b_tstr, "extra": b_extra,
        "checks": selection_checks(b_stats, real_stats, b_tstr["ic_mean"], trtr["ic_mean"]),
    }

    # --- DDPM leger conditionnel (PCA + normalisation vol)
    ddpm = G.RegimeDDPM(n_components=DDPM_COMPONENTS, steps=DDPM_STEPS,
                        n_steps=DDPM_N_STEPS, seed=seed).fit(X, y)
    g_windows = np.concatenate([ddpm.sample(r, N_PER_REGIME, seed=seed * 31 + r)
                                for r in range(G.N_REGIMES) if int((y == r).sum()) > 0], axis=0)
    g_stats = G.stylized_stats_np(g_windows)
    g_rets, _g_fund = G.sample_world_from_model("regime_ddpm", ddpm, boot, N_BLOCKS, seed=seed)
    g_syn_df = pd.DataFrame(g_rets, columns=boot.columns)
    g_tstr, g_extra = _tstr_from_world(g_syn_df, train_ds, test_ds, seed)
    g_checks = selection_checks(g_stats, real_stats, g_tstr["ic_mean"], trtr["ic_mean"])
    out["ddpm"] = {
        "stats": g_stats, "tstr": g_tstr, "extra": g_extra, "checks": g_checks,
        "training": {"history": ddpm.info.get("history", []), "meta": ddpm.info.get("meta", {}),
                     "residual_std": ddpm.residual_std},
    }

    # --- WGAN-GP conditionnel (documente)
    if run_wgan:
        wgen, winfo = G.train_wgan(X, y, steps=WGAN_STEPS, n_critic=WGAN_N_CRITIC, seed=seed)
        w_windows = np.concatenate([G.sample_wgan(wgen, r, N_PER_REGIME, seed=seed * 31 + r)
                                    for r in range(G.N_REGIMES) if int((y == r).sum()) > 0], axis=0)
        w_stats = G.stylized_stats_np(w_windows)
        w_rets, _w_fund = G.sample_world_from_model("wgan", wgen, boot, N_BLOCKS, seed=seed)
        w_syn_df = pd.DataFrame(w_rets, columns=boot.columns)
        w_tstr, w_extra = _tstr_from_world(w_syn_df, train_ds, test_ds, seed)
        w_checks = selection_checks(w_stats, real_stats, w_tstr["ic_mean"], trtr["ic_mean"])
        out["wgan"] = {
            "stats": w_stats, "tstr": w_tstr, "extra": w_extra, "checks": w_checks,
            "training": {"history": winfo["history"], "meta": winfo["meta"]},
        }

    # --- selection pre-enregistree
    if out["ddpm"]["checks"]["passed"]:
        selected = "regime_ddpm"
    elif run_wgan and out["wgan"]["checks"]["passed"]:
        selected = "wgan"
    else:
        selected = "bootstrap"
    out["selected"] = selected
    out["rule"] = ("DDPM (PCA k=64 + normalisation vol) retenu si kurt_ratio>=0.5, "
                   "|dACF1|<=max(0.10, 0.5*|ACF1_real|), |dXcorr|<=0.10, std_ratio in [0.5,2], "
                   "TSTR_IC>0 et >=0.25*TRTR_IC ; sinon WGAN-GP si passe ; sinon bootstrap "
                   "par blocs conditionne par regime.")
    return out
