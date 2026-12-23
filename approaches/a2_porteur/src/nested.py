"""Nested walk-forward : selection d'hyperparametres DANS la fenetre train.

Protocole (pre-enregistre A2-E31 / A2-E32) :
- pour chaque fold (train 365, test 90, embargo 7), on choisit la config dans une
  grille en evaluant son Sharpe net sur les ``selection_days`` derniers jours de la
  fenetre train uniquement (warm-up inclus dans le train ; le dernier jour de train
  est exclu pour que le rendement t -> t+1 reste dans le train) ;
- la config choisie est appliquee a la fenetre test suivante (jamais utilisee pour
  le choix) ; les poids OOS sont le collage des fenetres test ;
- convention de funding realiste ``f_{t+1}``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from socle.backtest.metrics import sharpe
from socle.backtest.walkforward import purged_splits

from .signals import apply_rebalance, apply_vol_target, build_signal, net_returns, quantile_weights


def _cfg_key(cfg: dict) -> tuple:
    return (int(cfg["window"]), int(cfg["min_age"]))


def _select_weights(z_slice: pd.DataFrame, closes_slice: pd.DataFrame,
                    elig_slice: pd.DataFrame, billed_slice: pd.DataFrame,
                    cfg: dict) -> pd.DataFrame:
    w = quantile_weights(z_slice, quantile=float(cfg["quantile"]))
    w = apply_rebalance(w, 1)
    vt = cfg.get("vol_target")
    if vt is not None:
        w = apply_vol_target(w, closes_slice, funding_billed=billed_slice,
                             target_vol=float(vt), vol_window=30, max_leverage=2.0)
    return w


def nested_walkforward(funding: pd.DataFrame, closes: pd.DataFrame, elig: pd.DataFrame, *,
                       grid: list[dict], lag: int = 0, train: int = 365, test: int = 90,
                       embargo: int = 7, selection_days: int = 180) -> tuple[pd.DataFrame, list[dict]]:
    """Retourne (poids OOS colles, journal des choix par fold)."""
    if not grid:
        raise ValueError("grille vide")
    n = len(closes)
    zs: dict[tuple, pd.DataFrame] = {}
    for cfg in grid:
        key = _cfg_key(cfg)
        if key not in zs:
            zs[key] = build_signal(funding, closes, elig, window=key[0], lag=int(lag),
                                   min_age=key[1])
    billed = funding.shift(-1)
    oos_w = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    journal: list[dict] = []
    full_cache: dict[tuple, pd.DataFrame] = {}
    for k, (tr_s, tr_e, te_s, te_e) in enumerate(purged_splits(n, int(train), int(test), int(embargo))):
        val_start = max(tr_s + 35, tr_e - int(selection_days))
        val_end = tr_e - 1  # t <= tr_e-2 : close[t+1] <= close[tr_e-1] reste dans le train
        sl = slice(tr_s, tr_e)
        c_s = closes.iloc[sl]
        e_s = elig.iloc[sl]
        f_s = billed.iloc[sl]
        i0 = val_start - tr_s
        i1 = val_end - tr_s
        # regroupe la grille par (window, min_age, quantile) : poids de base et vol
        # realises calcules une seule fois par groupe, puis reutilises pour les
        # variantes avec / sans vol target.
        combos: dict[tuple, list[dict]] = {}
        for cfg in grid:
            key = (int(cfg["window"]), int(cfg["min_age"]), float(cfg["quantile"]))
            combos.setdefault(key, []).append(cfg)
        scored: list[tuple[float, dict]] = []
        for key, cfgs in combos.items():
            z_s = zs[(key[0], key[1])].iloc[sl]
            w_base = apply_rebalance(quantile_weights(z_s, quantile=key[2]), 1)
            if float(w_base.abs().sum().sum()) <= 0.0:
                continue
            r_base = net_returns(w_base, c_s, funding_billed=f_s)
            rv = r_base.rolling(30, min_periods=30).std().shift(1) * np.sqrt(365.0)
            for cfg in cfgs:
                vt = cfg.get("vol_target")
                if vt is None:
                    r = r_base
                else:
                    scale = (float(vt) / rv).replace([np.inf, -np.inf], np.nan)
                    scale = scale.clip(lower=0.0, upper=2.0).fillna(1.0)
                    r = net_returns(w_base.mul(scale, axis=0), c_s, funding_billed=f_s)
                sc = float(sharpe(r.iloc[i0:i1])) if i1 > i0 + 1 else -1e9
                scored.append((sc, cfg))
        scored.sort(key=lambda t: (-t[0], int(t[1]["window"]), int(t[1]["min_age"]),
                                   0 if t[1].get("vol_target") is None else 1,
                                   float(t[1]["quantile"])))
        best = dict(scored[0][1])
        journal.append({
            "fold": k,
            "train_start": str(closes.index[tr_s].date()),
            "train_end": str(closes.index[tr_e - 1].date()),
            "test_start": str(closes.index[te_s].date()),
            "test_end": str(closes.index[min(te_e, n) - 1].date()),
            "chosen": best,
            "inner_sharpe": float(scored[0][0]),
            "inner_sharpe_by_cfg": [
                {"window": int(c["window"]), "min_age": int(c["min_age"]),
                 "quantile": float(c["quantile"]),
                 "vol_target": None if c.get("vol_target") is None else float(c["vol_target"]),
                 "inner_sharpe": float(s)} for s, c in scored],
        })
        # applique la config choisie a la fenetre test (poids calcules sur le panel complet, causals)
        ck = (int(best["window"]), int(best["min_age"]), float(best["quantile"]),
              None if best.get("vol_target") is None else float(best["vol_target"]))
        if ck not in full_cache:
            full_cache[ck] = _select_weights(zs[_cfg_key(best)], closes, elig, billed, best)
        w_full = full_cache[ck]
        # remplit aussi l'embargo qui suit (le book continue) pour eviter un turnover artificiel
        end_fill = min(te_e + int(embargo), n)
        oos_w.iloc[te_s:end_fill] = w_full.iloc[te_s:end_fill].to_numpy()
    return oos_w, journal


def default_grid(full: bool = True) -> list[dict]:
    """Grilles pre-enregistrees E31 (24 configs) et E32 (12 configs, min_age=90 fixe)."""
    ages = (0, 90) if full else (90,)
    out = []
    for window in (3, 7, 14):
        for q in (0.2, 0.3):
            for age in ages:
                for vt in (None, 0.20):
                    out.append({"window": window, "quantile": q, "min_age": age, "vol_target": vt})
    return out
