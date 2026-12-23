#!/usr/bin/env python
"""A5 « Le Monde » — run reproductible.

Usage :
  PY313="C:/Users/User/AppData/Local/Programs/Python/Python313/python.exe"
  "$PY313" -m approaches.a5_monde.run --out reports/A5.json
  (ou "$PY313" approaches/a5_monde/run.py --out reports/A5.json)

Etapes :
1. Pre-enregistre les essais A5-E01..E04 (trials.jsonl) AVANT toute evaluation.
2. E01 : validation du monde synthetique (DDPM/WGAN/bootstrap, faits stylises + TSTR).
3. E02 : modele reel pur (walk-forward purge 365/90/7).
4. E03 : meme modele augmente 1:1 avec le generateur retenu.
5. E04 : stress adversaire tsmom_30 / carry_7 sur scenarios synthetiques par regime.
6. Ecrit reports/A5.json + approaches/a5_monde/results/a5_results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from approaches.a5_monde.src import adversary as ADV  # noqa: E402
from approaches.a5_monde.src import data as D  # noqa: E402
from approaches.a5_monde.src import generator as G  # noqa: E402
from approaches.a5_monde.src import validation as V  # noqa: E402
from approaches.a5_monde.src.trading import (evaluate_weights, oos_mask, walk_forward)  # noqa: E402
from socle.backtest.costs import CostModel  # noqa: E402
from socle.baselines.rules import carry, tsmom  # noqa: E402
from socle.registry.trials import count_trials, load_chain, preregister  # noqa: E402

APPROACH = "A5"
TRIALS_PATH = ROOT / "approaches/a5_monde/trials.jsonl"
RESULTS_PATH = ROOT / "approaches/a5_monde/results/a5_results.json"

# seuils de survie COMMON
THRESHOLDS = {"sharpe_min": 0.8, "t_min": 2.0, "dsr_min": 0.95, "max_dd_max": 0.25,
              "sharpe_x2_min": 0.8, "tsmom_30_sharpe": 0.7405292566712054,
              "random_5_5_sharpe": -0.23901247778106963}

TRIAL_SPECS = [
    {
        "id": "A5-E01",
        "hypothese": ("Un generateur conditionnel par regime (DDPM leger PCA+vol ou WGAN-GP) "
                      "reproduit les faits stylises (kurtosis, ACF|r|, correlation croisee) et "
                      "transfere en TSTR (train synthetique -> test reel)."),
        "features": ("fenetres 20 j x 30 actifs top volume, regimes causaux vol20 x tendance20 ; "
                     "features prix 7 (ret_1..20, vol_7/20) pour TSTR"),
        "modele": ("DDPM PCA k=64 + normalisation vol (prefere) ; WGAN-GP conditionnel ; "
                   "bootstrap par blocs conditionnel (repli) ; HistGradientBoosting TSTR"),
        "metrique": "stylized checks + tstr_ic / trtr_ic",
        "seuil": ("kurt_ratio>=0.5 ; |dACF1|<=max(0.10,0.5|ACF1_real|) ; |dXcorr|<=0.10 ; "
                  "std_ratio in [0.5,2] ; TSTR_IC>0 et >=0.25*TRTR_IC"),
        "split": "train 2023-01-01..2023-12-31 ; test 2024-01-01..2024-06-30",
    },
    {
        "id": "A5-E02",
        "hypothese": ("Reference E02 : un modele cross-section HistGB sur 7 features prix "
                      "walk-forward (365/90/7) atteint les seuils COMMON sur reel pur."),
        "features": "ret_1, ret_3, ret_7, ret_14, ret_20, vol_7, vol_20 ; label z-score J+1",
        "modele": ("HistGradientBoostingRegressor(max_iter=200, lr=0.05, max_depth=4, "
                   "min_samples_leaf=50, l2=1.0) ; poids z-score borne +/-2sigma, dollar-neutre |w|=1"),
        "metrique": "sharpe_net_oos",
        "seuil": 0.8,
    },
    {
        "id": "A5-E03",
        "hypothese": ("Augmentation 1:1 par monde synthetique conditionnel (generateur retenu "
                      "E01, fenetre train 365 j) : le Sharpe OOS net du modele augmente depasse "
                      "celui du modele reel pur (E02) ET tous les seuils COMMON."),
        "features": "identiques E02 (reel) + lignes synthetiques 30 actifs meme schema",
        "modele": "idem E02, fit sur reel + synthetique (ratio 1:1, seed fixe)",
        "metrique": "sharpe_net_oos_aug vs sharpe_net_oos_real",
        "seuil": "sharpe_aug > sharpe_real et Sharpe>=0.8, t>=2, DSR>=0.95, maxDD<0.25, Sharpe_x2>=0.8",
    },
    {
        "id": "A5-E04",
        "hypothese": ("Stress adversaire : des scenarios synthetiques conditionnes par regime "
                      "revelent des regimes ou tsmom_30 et carry_7 perdent (queue de Sharpe)."),
        "features": "monde synthetique 30 actifs (+ funding bootstrap), 120 j = 30 burn-in + 90 eval",
        "modele": "tsmom_30 et carry_7 du socle (couts 6 bps)",
        "metrique": "sharpe_mean / sharpe_p05 / maxDD_p95 par regime",
        "seuil": "descriptif (pas de seuil GO)",
    },
    {
        "id": "A5-E05",
        "hypothese": ("Robustesse turnover : le modele E02 a un turnover tres eleve (scores "
                      "bruites) ; moyenner les scores sur 5 jours (causal) doit reduire le "
                      "turnover et donner une reference realiste (reel pur lisse)."),
        "features": "identiques E02 ; score = moyenne glissante causale 5 j des predictions",
        "modele": "idem E02 avec lissage des scores 5 j",
        "metrique": "sharpe_net_oos",
        "seuil": 0.8,
    },
    {
        "id": "A5-E06",
        "hypothese": ("Test de robustesse de l'apport : avec scores lisses 5 j, le modele "
                      "augmente (generateur retenu E01) depasse-t-il le reel pur lisse E05 ?"),
        "features": "identiques E05 + lignes synthetiques 1:1",
        "modele": "idem E05, fit reel + synthetique",
        "metrique": "sharpe_net_oos_aug vs sharpe_net_oos_real_smooth",
        "seuil": ("GO si (E03>E02 ou E06>E05) ET Sharpe augmente >=0.8, t>=2, DSR>=0.95, "
                  "maxDD<0.25, Sharpe_x2>=0.8, bat tsmom_30"),
    },
]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o


def ensure_trials(path: Path, specs: list[dict]) -> list[str]:
    """Pre-enregistre les essais manquants (idempotent) ; retourne les ids ajoutes."""
    existing = {e.get("id") for e in load_chain(path).get("entries", [])}
    added = []
    for spec in specs:
        if spec["id"] in existing:
            continue
        entry = dict(spec)
        entry["date_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        preregister(path, entry)
        added.append(spec["id"])
    return added


def make_augmenter(selected: str, rets_dense: pd.DataFrame, funding_dense: pd.DataFrame,
                   regimes: pd.DataFrame, seed: int, n_blocks: int = V.N_BLOCKS,
                   min_windows: int = 150):
    """Retourne augmenter(train_dates, seed_fold) -> DataFrame synthetique ou None."""
    dates_dense = rets_dense.index
    dense_cols = list(rets_dense.columns)

    def augmenter(train_dates, seed_fold: int):
        train_dates = pd.DatetimeIndex(train_dates)
        fit_end = train_dates[-1]
        X, y, starts = D.build_windows(rets_dense, regimes, window=D.WINDOW, end=fit_end)
        if len(X) == 0:
            return None
        keep = np.array([dates_dense[i] >= train_dates[0] for i in starts])
        X, y = X[keep], y[keep]
        if len(X) < min_windows:
            return None
        boot = G.ConditionalBlockBootstrap(rets_dense, funding_dense, regimes,
                                           window=D.WINDOW, fit_end=fit_end)
        if selected == "regime_ddpm":
            ddpm = G.RegimeDDPM(n_components=V.DDPM_COMPONENTS, steps=V.DDPM_STEPS,
                                n_steps=V.DDPM_N_STEPS, seed=seed).fit(X, y)
            rets_syn, _ = G.sample_world_from_model("regime_ddpm", ddpm, boot, n_blocks,
                                                    seed=seed_fold)
        elif selected == "wgan":
            gen, _info = G.train_wgan(X, y, steps=V.WGAN_STEPS, n_critic=V.WGAN_N_CRITIC,
                                      seed=seed)
            rets_syn, _ = G.sample_world_from_model("wgan", gen, boot, n_blocks,
                                                    seed=seed_fold)
        else:
            rets_syn, _ = boot.sample_world(n_blocks, seed=seed_fold)
        syn_df = pd.DataFrame(rets_syn, columns=dense_cols)
        from approaches.a5_monde.src.features import build_dataset
        return build_dataset(syn_df, None, None)

    return augmenter


def baseline_refs(panel: pd.DataFrame, closes: pd.DataFrame, funding_w: pd.DataFrame | None,
                  elig: pd.DataFrame, mask: np.ndarray, cost: CostModel,
                  n_trials: int) -> dict:
    """Baselines socle recalculees sur l'echantillon tronque <= 2026-05-31 (reference)."""
    out = {}
    for name, fn in (("tsmom_30", lambda p: tsmom(p, 30)), ("carry_7", lambda p: carry(p, 7))):
        w = fn(panel).reindex(index=closes.index, columns=closes.columns).fillna(0.0)
        w = w.where(elig, 0.0)
        den = w.abs().sum(axis=1).replace(0.0, np.nan)
        w = w.div(den, axis=0).fillna(0.0)
        m = evaluate_weights(w, closes, funding_w, mask, n_trials=n_trials, cost=cost)
        m2 = evaluate_weights(w, closes, funding_w, mask, n_trials=n_trials, cost=cost, mult=2.0)
        out[name] = {"sharpe": m["sharpe"], "t": m["t_stat"], "dsr": m["dsr"],
                     "max_dd": m["max_drawdown"], "turnover": m["turnover"],
                     "sharpe_x2": m2["sharpe"]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/A5.json")
    ap.add_argument("--store", default=D.STORE_ROOT)
    ap.add_argument("--trials", default=str(TRIALS_PATH))
    ap.add_argument("--results", default=str(RESULTS_PATH))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-wgan", action="store_true")
    args = ap.parse_args(argv)

    trials_path = Path(args.trials)
    if not trials_path.is_absolute():
        trials_path = ROOT / trials_path
    results_path = Path(args.results)
    if not results_path.is_absolute():
        results_path = ROOT / results_path

    # ---- 1. PRE-ENREGISTREMENT (avant toute evaluation)
    added = ensure_trials(trials_path, TRIAL_SPECS)
    n_trials = count_trials(trials_path)
    print(f"[A5] trials pre-enregistres ajoutes: {added} ; n_trials={n_trials}")

    # ---- 2. DONNEES (tronquees <= 2026-05-31, hold-out interdit)
    panel = D.load_panel(args.store)
    assert panel["ts"].max() <= D.PANEL_END, "hold-out depasse !"
    closes = D.pivot(panel, "close")
    rets = D.returns_wide(closes)
    funding_w = D.pivot(panel, "funding").reindex(index=rets.index, columns=closes.columns)
    elig = D.eligibility(panel).reindex(index=rets.index, columns=closes.columns).fillna(False)
    dates = rets.index
    dense, fund_dense = D.dense_matrix(panel)
    regimes = D.regime_series(dense)
    print(f"[A5] panel {panel['ts'].min().date()} -> {panel['ts'].max().date()} ; "
          f"{len(dates)} dates ; dense {dense.shape} ; regimes "
          f"{regimes['regime'].value_counts().sort_index().to_dict()}")

    # ---- 3. E01 : validation du monde synthetique
    val = V.run_validation(dense, fund_dense, regimes, seed=args.seed,
                           run_wgan=not args.skip_wgan)
    selected = val["selected"]
    print(f"[A5] E01 selection={selected} ; ddpm passed={val['ddpm']['checks']['passed']} "
          f"(tstr_ic={val['ddpm']['tstr']['ic_mean']:.4f} vs trtr={val['trtr']['ic_mean']:.4f}) ; "
          f"bootstrap tstr_ic={val['bootstrap']['tstr']['ic_mean']:.4f}")

    # ---- 4. E02 / E03 : walk-forward reel pur vs augmente
    cost = CostModel(taker_bps=5.0, slippage_bps=1.0)
    mask = oos_mask(len(dates))
    w_real, folds_real = walk_forward(dates, closes.columns, rets, elig, augmenter=None,
                                      seed=args.seed)
    m_real = evaluate_weights(w_real, closes, funding_w, mask, n_trials=n_trials, cost=cost)
    m_real_x2 = evaluate_weights(w_real, closes, funding_w, mask, n_trials=n_trials,
                                 cost=cost, mult=2.0)
    print(f"[A5] E02 reel pur: sharpe={m_real['sharpe']:.3f} t={m_real['t_stat']:.2f} "
          f"dd={m_real['max_drawdown']:.3f}")

    augmenter = make_augmenter(selected, dense, fund_dense, regimes, seed=args.seed)
    w_aug, folds_aug = walk_forward(dates, closes.columns, rets, elig, augmenter=augmenter,
                                    synthetic_ratio=1.0, seed=args.seed)
    m_aug = evaluate_weights(w_aug, closes, funding_w, mask, n_trials=n_trials, cost=cost)
    m_aug_x2 = evaluate_weights(w_aug, closes, funding_w, mask, n_trials=n_trials,
                                cost=cost, mult=2.0)
    print(f"[A5] E03 augmente ({selected}): sharpe={m_aug['sharpe']:.3f} "
          f"t={m_aug['t_stat']:.2f} dd={m_aug['max_drawdown']:.3f}")
    n_aug_folds = sum(1 for f in folds_aug if f.get("n_synth", 0) > 0)

    # ---- 4b. E05/E06 : robustesse turnover (scores lisses 5 j, causal)
    w_real_s, folds_real_s = walk_forward(dates, closes.columns, rets, elig, augmenter=None,
                                          seed=args.seed, score_smooth=5)
    m_real_s = evaluate_weights(w_real_s, closes, funding_w, mask, n_trials=n_trials, cost=cost)
    m_real_s_x2 = evaluate_weights(w_real_s, closes, funding_w, mask, n_trials=n_trials,
                                   cost=cost, mult=2.0)
    print(f"[A5] E05 reel pur lisse 5j: sharpe={m_real_s['sharpe']:.3f} "
          f"t={m_real_s['t_stat']:.2f} dd={m_real_s['max_drawdown']:.3f} "
          f"turn={m_real_s['turnover']:.3f}")
    w_aug_s, folds_aug_s = walk_forward(dates, closes.columns, rets, elig, augmenter=augmenter,
                                        synthetic_ratio=1.0, seed=args.seed, score_smooth=5)
    m_aug_s = evaluate_weights(w_aug_s, closes, funding_w, mask, n_trials=n_trials, cost=cost)
    m_aug_s_x2 = evaluate_weights(w_aug_s, closes, funding_w, mask, n_trials=n_trials,
                                  cost=cost, mult=2.0)
    print(f"[A5] E06 augmente lisse 5j: sharpe={m_aug_s['sharpe']:.3f} "
          f"t={m_aug_s['t_stat']:.2f} dd={m_aug_s['max_drawdown']:.3f} "
          f"turn={m_aug_s['turnover']:.3f}")

    # ---- 5. E04 : stress adversaire
    boot_full = G.ConditionalBlockBootstrap(dense, fund_dense, regimes, window=D.WINDOW,
                                            fit_end=dense.index[-1])
    gen_full = None
    if selected == "regime_ddpm":
        X_all, y_all, _st = D.build_windows(dense, regimes, window=D.WINDOW)
        gen_full = G.RegimeDDPM(n_components=V.DDPM_COMPONENTS, steps=V.DDPM_STEPS,
                                n_steps=V.DDPM_N_STEPS, seed=args.seed).fit(X_all, y_all)
    elif selected == "wgan":
        X_all, y_all, _st = D.build_windows(dense, regimes, window=D.WINDOW)
        gen_full, _ = G.train_wgan(X_all, y_all, steps=V.WGAN_STEPS,
                                   n_critic=V.WGAN_N_CRITIC, seed=args.seed)
    adv = ADV.run_adversary(boot_full, kind=selected, gen=gen_full, n_scenarios=40,
                            seed=args.seed)
    refs = baseline_refs(panel, closes, funding_w, elig, mask, cost, n_trials)
    print(f"[A5] E04 stress {selected}: tsmom p05={adv['pooled']['tsmom_30']['sharpe_p05']:.2f} "
          f"carry p05={adv['pooled']['carry_7']['sharpe_p05']:.2f}")

    # ---- 6. VERDICT
    sharpe_real = float(m_real["sharpe"])
    sharpe_aug = float(m_aug["sharpe"])
    sharpe_real_s = float(m_real_s["sharpe"])
    sharpe_aug_s = float(m_aug_s["sharpe"])
    tsmom_ref_sharpe = max(THRESHOLDS["tsmom_30_sharpe"], refs["tsmom_30"]["sharpe"])

    def build_checks(m_augmented, m_augmented_x2, m_real_only):
        sa = float(m_augmented["sharpe"])
        return {
            "augmente_bat_reel": bool(sa > float(m_real_only["sharpe"])),
            "sharpe_ge_0.8": bool(sa >= THRESHOLDS["sharpe_min"]),
            "t_ge_2": bool(m_augmented["t_stat"] >= THRESHOLDS["t_min"]),
            "dsr_ge_0.95": bool(m_augmented["dsr"] >= THRESHOLDS["dsr_min"]),
            "max_dd_lt_0.25": bool(m_augmented["max_drawdown"] < THRESHOLDS["max_dd_max"]),
            "sharpe_x2_ge_0.8": bool(m_augmented_x2["sharpe"] >= THRESHOLDS["sharpe_x2_min"]),
            "bat_tsmom_30": bool(sa > tsmom_ref_sharpe),
            "bat_random_5_5": bool(sa > THRESHOLDS["random_5_5_sharpe"]),
        }

    checks = build_checks(m_aug, m_aug_x2, m_real)
    checks_smooth = build_checks(m_aug_s, m_aug_s_x2, m_real_s)
    verdict = "GO" if (all(checks.values()) or all(checks_smooth.values())) else "NO-GO"

    results = {
        "approach": APPROACH, "verdict": verdict, "n_trials": int(n_trials),
        "selected_generator": selected, "checks": checks, "checks_smooth": checks_smooth,
        "thresholds": THRESHOLDS,
        "e01_validation": val,
        "e02_real": {"metrics": m_real, "sharpe_x2": m_real_x2["sharpe"],
                     "folds": folds_real},
        "e03_augmented": {"metrics": m_aug, "sharpe_x2": m_aug_x2["sharpe"],
                          "folds": folds_aug, "n_folds_with_synthetic": int(n_aug_folds)},
        "e05_real_smooth5": {"metrics": m_real_s, "sharpe_x2": m_real_s_x2["sharpe"],
                             "folds": folds_real_s},
        "e06_augmented_smooth5": {"metrics": m_aug_s, "sharpe_x2": m_aug_s_x2["sharpe"],
                                  "folds": folds_aug_s},
        "e04_adversary": adv, "baseline_refs_truncated": refs,
        "data": {"first": str(dates.min().date()), "last": str(dates.max().date()),
                 "n_dates": int(len(dates)), "n_oos": int(mask.sum()),
                 "n_symbols": int(closes.shape[1]),
                 "dense_shape": list(dense.shape)},
        "trial_ids": [e.get("id") for e in load_chain(trials_path).get("entries", [])],
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(_jsonable(results), indent=1, ensure_ascii=False),
                            encoding="utf-8")

    notes = (
        f"Generateur retenu E01: {selected}. Reel pur sharpe={sharpe_real:.3f} "
        f"(t={m_real['t_stat']:.2f}, dd={m_real['max_drawdown']:.3f}); "
        f"augmente sharpe={sharpe_aug:.3f} (t={m_aug['t_stat']:.2f}, "
        f"dsr={m_aug['dsr']:.3f}, dd={m_aug['max_drawdown']:.3f}, "
        f"x2={m_aug_x2['sharpe']:.3f}); lisse 5j reel={sharpe_real_s:.3f} "
        f"vs augmente={sharpe_aug_s:.3f}. "
        f"Seuils manques (E03): {[k for k, v in checks.items() if not v]}; "
        f"(E06): {[k for k, v in checks_smooth.items() if not v]}. "
        f"Stress {selected}: tsmom_30 sharpe p05={adv['pooled']['tsmom_30']['sharpe_p05']:.2f}, "
        f"carry_7 p05={adv['pooled']['carry_7']['sharpe_p05']:.2f}. "
        f"n_trials={n_trials}; hold-out 2026-06-01..2026-12-21 non utilise."
    )
    report = {
        "approach": APPROACH, "verdict": verdict, "n_trials": int(n_trials),
        "sharpe_oos": sharpe_aug, "t": float(m_aug["t_stat"]), "dsr": float(m_aug["dsr"]),
        "max_dd": float(m_aug["max_drawdown"]), "sharpe_x2": float(m_aug_x2["sharpe"]),
        "turnover": float(m_aug["turnover"]), "notes": notes,
        "sharpe_oos_real_only": sharpe_real,
        "t_real_only": float(m_real["t_stat"]),
        "smooth5": {
            "sharpe_real_only": sharpe_real_s, "t_real_only": float(m_real_s["t_stat"]),
            "sharpe_augmented": sharpe_aug_s, "t_augmented": float(m_aug_s["t_stat"]),
            "dsr_augmented": float(m_aug_s["dsr"]), "max_dd_augmented": float(m_aug_s["max_drawdown"]),
            "sharpe_x2_augmented": float(m_aug_s_x2["sharpe"]),
            "turnover_augmented": float(m_aug_s["turnover"]),
        },
        "selected_generator": selected,
        "checks": checks, "checks_smooth": checks_smooth,
        "adversary": {
            "pooled_tsmom_30": adv["pooled"]["tsmom_30"],
            "pooled_carry_7": adv["pooled"]["carry_7"],
            "worst_regime": adv["worst_regime"],
        },
        "validation": {
            "ddpm_checks": val["ddpm"]["checks"],
            "bootstrap_checks": val["bootstrap"]["checks"],
            "trtr_ic": val["trtr"]["ic_mean"],
            "wgan_checks": (val.get("wgan", {}).get("checks") if "wgan" in val else None),
        },
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_jsonable(report), indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"[A5] verdict={verdict} checks={checks}")
    print(f"[A5] -> {out_path}")
    print(f"[A5] -> {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
