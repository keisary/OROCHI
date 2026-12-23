"""Assemblage du système composite : experts → gating régime → overlay de risque."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from socle.backtest.walkforward import purged_splits

from .evaluate import BASE_COST
from .experts import (
    carry_weights, expert_returns, meta_weights, momentum_weights, reversal_weights,
)
from .gating import gated_weights, static_weights
from .overlay import risk_overlay
from .regime import build_regime_features, fold_regime_models

TRAIN, TEST, EMBARGO = 365, 90, 7
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "cache"


def _expert_key(name: str, cfg: dict, seed: int) -> tuple:
    if name == "momentum":
        return ("momentum", int(cfg.get("mom_lookback", 30)), bool(cfg.get("mom_vol_scaled", False)),
                int(cfg.get("mom_vol_window", 30)))
    if name == "carry":
        return ("carry", int(cfg.get("carry_window", 7)), int(cfg.get("carry_lag", 1)),
                float(cfg.get("carry_quantile", 0.2)), str(cfg.get("carry_scheme", "quantile")))
    if name == "reversal":
        return ("reversal", int(cfg.get("rev_lookback", 5)))
    if name == "meta":
        return ("meta", int(seed), float(cfg.get("meta_threshold", 0.55)),
                int(cfg.get("meta_horizon", 14)), float(cfg.get("meta_k", 1.5)))
    return (name,)


def build_experts(data: dict, names: list[str], cfg: dict, seed: int = 42,
                  cache_dir: str | Path | None = DEFAULT_CACHE,
                  cache: dict | None = None) -> dict[str, pd.DataFrame]:
    """Construit les matrices de poids des experts demandés (causales, |w|=1)."""
    closes, elig = data["close"], data["elig"]
    ex: dict[str, pd.DataFrame] = {}
    for name in names:
        key = _expert_key(name, cfg, seed)
        if cache is not None and key in cache:
            ex[name] = cache[key]
            continue
        if name == "momentum":
            ex[name] = momentum_weights(
                closes, elig, lookback=int(cfg.get("mom_lookback", 30)),
                vol_scaled=bool(cfg.get("mom_vol_scaled", False)),
                vol_window=int(cfg.get("mom_vol_window", 30)),
            )
        elif name == "carry":
            if data.get("funding") is None:
                raise ValueError("expert carry: funding absent")
            ex[name] = carry_weights(
                data["funding"], elig, window=int(cfg.get("carry_window", 7)),
                lag=int(cfg.get("carry_lag", 1)), quantile=float(cfg.get("carry_quantile", 0.2)),
                scheme=str(cfg.get("carry_scheme", "quantile")),
            )
        elif name == "reversal":
            ex[name] = reversal_weights(closes, elig, lookback=int(cfg.get("rev_lookback", 5)))
        elif name == "meta":
            cp = None
            if cache_dir is not None:
                cd = Path(cache_dir)
                cd.mkdir(parents=True, exist_ok=True)
                cp = str(cd / f"meta_s{int(seed)}_thr{cfg.get('meta_threshold', 0.55)}.pkl")
            ex[name] = meta_weights(
                data, threshold=float(cfg.get("meta_threshold", 0.55)), seed=int(seed),
                horizon=int(cfg.get("meta_horizon", 14)), k_barrier=float(cfg.get("meta_k", 1.5)),
                cache_path=cp,
            )
        else:
            raise ValueError(f"expert inconnu: {name!r}")
        if cache is not None:
            cache[key] = ex[name]
    return ex


def default_config() -> dict:
    """Configuration de référence du système composite (pré-enregistrée dans trials.jsonl)."""
    return {
        "experts": ["momentum", "carry", "reversal", "meta"],
        "mom_lookback": 30,
        "mom_vol_scaled": False,
        "carry_window": 7,
        "carry_lag": 1,
        "carry_quantile": 0.2,
        "carry_scheme": "quantile",
        "rev_lookback": 5,
        "meta_threshold": 0.55,
        "combo": "static",                       # "static" | "learned"
        "static_weights": {"momentum": 0.4, "carry": 0.2, "reversal": 0.0, "meta": 0.4},
        "regime": {"kind": "hmm", "n_states": 2, "thresh_mode": "rolling"},
        "gating": {"shrink": 0.3, "min_days": 20, "allow_cash": True},
        "overlay": {
            "target_vol": 0.25, "vol_window": 30, "vol_min_periods": 15,
            "vol_floor": 0.05, "k_max": 1.0,
            "dd_soft": 0.08, "dd_hard": 0.16, "dd_floor": 0.25,
            "max_weight": 0.05, "smooth_alpha": 0.4, "start_idx": TRAIN,
        },
    }


def build_system_weights(data: dict, cfg: dict, seed: int = 42,
                         cache_dir: str | Path | None = DEFAULT_CACHE,
                         cache: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Poids finaux (après gating et overlay) + informations de diagnostic."""
    dates = data["dates"]
    closes = data["close"]
    funding = data["funding"]
    names = list(cfg["experts"])
    experts = build_experts(data, names, cfg, seed=seed, cache_dir=cache_dir, cache=cache)
    combined = str(cfg.get("combo", "static"))
    info: dict = {"experts": names, "combo": combined, "seed": int(seed)}

    if combined == "static":
        w_target = static_weights(experts, cfg["static_weights"]).reindex(index=dates, columns=closes.columns).fillna(0.0)
    elif combined == "learned":
        rg = cfg.get("regime", {})
        gp = cfg.get("gating", {})
        kind = str(rg.get("kind", "hmm"))
        n_states = int(rg.get("n_states", 2))
        splits = list(purged_splits(len(dates), TRAIN, TEST, EMBARGO))
        rkey = ("regime", kind, n_states, str(rg.get("thresh_mode", "rolling")), int(seed))
        if cache is not None and rkey in cache:
            folds = cache[rkey]
        else:
            obs, trend, mvol = build_regime_features(data)
            folds = fold_regime_models(obs, trend, mvol, splits, kind=kind, n_states=n_states,
                                       seed=seed, thresh_mode=str(rg.get("thresh_mode", "rolling")))
            if cache is not None:
                cache[rkey] = folds
        er = pd.DataFrame({e: expert_returns(experts[e], closes, funding, BASE_COST) for e in names})
        warmup = {e: 1.0 / len(names) for e in names}
        w_target, gates_log = gated_weights(
            experts, er, folds, dates, closes.columns, n_states, warmup_alloc=warmup,
            shrink=float(gp.get("shrink", 0.3)), min_days=int(gp.get("min_days", 20)),
            allow_cash=bool(gp.get("allow_cash", True)),
        )
        info["regime"] = {"kind": kind, "n_states": n_states,
                          "thresh_mode": rg.get("thresh_mode", "rolling")}
        info["gating_last"] = [[round(float(x), 4) for x in row] for row in gates_log[-1]]
    else:
        raise ValueError(f"combo inconnu: {combined!r}")

    ov = cfg.get("overlay")
    if ov:
        w_final, odiag = risk_overlay(w_target, closes, funding, BASE_COST, **ov)
        info["overlay_diag"] = {k: round(float(v), 4) for k, v in odiag.items()}
    else:
        w_final = w_target
        info["overlay_diag"] = None
    return w_final, info
