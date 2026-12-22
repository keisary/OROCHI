"""Walk-forward, portefeuille et évaluation des essais A7."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits
from socle.baselines.rules import tsmom

from .graph import adjacency_tensor
from .model import fit_predict
from .panel import PROTO, TARGET_HORIZON, oos_mask

# Slate pré-enregistré (cf. trials.jsonl). E01 = essai primaire, E02 = contrôle MLP.
DEFAULT_TRIALS = [
    {"id": "A7-E01", "role": "primary", "kind": "gcn", "k": 5, "hidden": 32, "layers": 2,
     "epochs": 30, "lr": 1e-3, "weight_decay": 1e-3, "dropout": 0.0, "batch_size": 64,
     "portfolio": "continuous", "seed": 42},
    {"id": "A7-E02", "role": "control_mlp", "kind": "mlp", "k": 5, "hidden": 32, "layers": 2,
     "epochs": 30, "lr": 1e-3, "weight_decay": 1e-3, "dropout": 0.0, "batch_size": 64,
     "portfolio": "continuous", "seed": 42},
    {"id": "A7-E03", "role": "variant_k10", "kind": "gcn", "k": 10, "hidden": 32, "layers": 2,
     "epochs": 30, "lr": 1e-3, "weight_decay": 1e-3, "dropout": 0.0, "batch_size": 64,
     "portfolio": "continuous", "seed": 42},
    {"id": "A7-E04", "role": "variant_top10", "kind": "gcn", "k": 5, "hidden": 32, "layers": 2,
     "epochs": 30, "lr": 1e-3, "weight_decay": 1e-3, "dropout": 0.0, "batch_size": 64,
     "portfolio": "top", "n_long": 10, "n_short": 10, "seed": 42},
]


def walk_forward_scores(data: dict, adj: np.ndarray, cfg: dict,
                        device: str = "cpu") -> np.ndarray:
    """Pour chaque fold purgé (train 365 / test 90 / embargo 7) : entraîne et prédit.

    Purge supplémentaire : les 7 derniers jours du train sont exclus de la
    supervision car leur cible fwd_ret_7 déborde sur l'embargo / le test.
    """
    T = len(data["dates"])
    X = torch.as_tensor(data["X"], device=device)
    A = torch.as_tensor(adj, device=device)
    M = torch.as_tensor(data["ymask"].astype(np.float32), device=device)
    Y = torch.as_tensor(data["y"], device=device)
    scores = np.zeros((T, data["X"].shape[1]), dtype=np.float32)
    folds = list(purged_splits(T, PROTO["train"], PROTO["test"], PROTO["embargo"]))
    purge = int(TARGET_HORIZON)
    for tr_s, tr_e, te_s, te_e in folds:
        tr_idx = [i for i in range(tr_s, max(tr_s, tr_e - purge)) if data["ymask"][i].any()]
        if not tr_idx:
            continue
        tr_idx = torch.as_tensor(tr_idx, device=device)
        te_idx = torch.arange(te_s, te_e, device=device)
        pred = fit_predict(
            cfg["kind"], X[tr_idx], A[tr_idx], M[tr_idx], Y[tr_idx],
            X[te_idx], A[te_idx],
            hidden=cfg.get("hidden", 32), layers=cfg.get("layers", 2),
            epochs=cfg.get("epochs", 30), lr=cfg.get("lr", 1e-3),
            weight_decay=cfg.get("weight_decay", 1e-3),
            batch_size=cfg.get("batch_size", 64), dropout=cfg.get("dropout", 0.0),
            seed=cfg.get("seed", 42), device=device,
        )
        scores[te_s:te_e] = pred
    return scores


def scores_to_weights(scores: np.ndarray, sym_idx: np.ndarray, n_nodes: np.ndarray,
                      dates, symbols, mode: str = "continuous", n_long: int = 10,
                      n_short: int = 10) -> pd.DataFrame:
    """Convertit les scores par nœud en poids |w| = 1 (dollar-neutres) par date."""
    T = len(dates)
    W = np.zeros((T, len(symbols)), dtype=float)
    for i in range(T):
        n = int(n_nodes[i])
        if n < 4:
            continue
        s = np.asarray(scores[i, :n], dtype=float)
        sel = np.asarray(sym_idx[i, :n], dtype=int)
        if mode == "continuous":
            d = s - s.mean()
            den = float(np.abs(d).sum())
            if den > 1e-12:
                W[i, sel] = d / den
        elif mode == "top":
            nl = min(int(n_long), n // 2)
            ns = min(int(n_short), n - nl)
            if nl <= 0 or ns <= 0:
                continue
            order = np.argsort(-s, kind="mergesort")
            longs = order[:nl]
            shorts = order[n - ns:]
            W[i, sel[longs]] = 0.5 / nl
            W[i, sel[shorts]] = -0.5 / ns
        else:
            raise ValueError(f"unknown portfolio mode: {mode!r}")
    return pd.DataFrame(W, index=dates, columns=symbols)


def evaluate_trial(cfg: dict, data: dict, n_trials: int,
                   device: str = "cpu") -> dict:
    """Entraîne/prédit en walk-forward et évalue l'essai (coûts x1, x1.5, x2)."""
    adj = adjacency_tensor(data["C"], data["mask"], int(cfg.get("k", 5)))
    scores = walk_forward_scores(data, adj, cfg, device=device)
    w = scores_to_weights(
        scores, data["sym_idx"], data["n_nodes"], data["dates"], data["symbols"],
        mode=cfg.get("portfolio", "continuous"),
        n_long=cfg.get("n_long", 10), n_short=cfg.get("n_short", 10),
    )
    dates = data["dates"]
    mask = oos_mask(len(dates))
    base = CostModel(taker_bps=5.0, slippage_bps=1.0)
    out = {"id": cfg["id"], "role": cfg.get("role", ""), "cfg": dict(cfg)}
    for mult in (1.0, 1.5, 2.0):
        res = run_panel_backtest(w, data["closes"], base.scaled(mult),
                                 funding_daily=data["funding_daily"])
        m = summarize_metrics(res["returns"][mask], weights=w[mask], n_trials=n_trials)
        out[f"metrics_x{mult:g}"] = m
    out["scores"] = scores
    out["weights"] = w
    out["adj"] = adj
    return out


def reference_tsmom_30(data: dict, n_trials: int) -> dict:
    """Référence tsmom_30 (règle S0) évaluée sur exactement le même OOS tronqué."""
    closes = data["closes"]
    panel = closes.rename_axis("ts").reset_index().melt(
        id_vars="ts", var_name="symbol", value_name="close")
    panel = panel.dropna(subset=["close"])
    w = tsmom(panel, 30)
    w = w.reindex(index=closes.index, columns=closes.columns).fillna(0.0)
    w = w.where(data["elig"].reindex(index=closes.index, columns=closes.columns).fillna(False), 0.0)
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    w = w.div(den, axis=0).fillna(0.0)
    mask = oos_mask(len(closes))
    res = run_panel_backtest(w, closes, CostModel(taker_bps=5.0, slippage_bps=1.0),
                             funding_daily=data["funding_daily"])
    return summarize_metrics(res["returns"][mask], weights=w[mask], n_trials=n_trials)


def compute_verdict(primary: dict, mlp: dict) -> tuple[bool, dict]:
    """GO si et seulement si TOUS les seuils COMMON passent ET GCN > MLP."""
    m1 = primary["metrics_x1"]
    m2 = primary["metrics_x2"]
    checks = {
        "sharpe_oos_ge_0.80": bool(m1["sharpe"] >= 0.80),
        "t_ge_2.00": bool(m1["t_stat"] >= 2.00),
        "dsr_ge_0.95": bool(m1["dsr"] >= 0.95),
        "max_dd_lt_0.25": bool(m1["max_drawdown"] < 0.25),
        "sharpe_x2_ge_0.80": bool(m2["sharpe"] >= 0.80),
        "beats_tsmom_30": bool(m1["sharpe"] > 0.80 and m1["t_stat"] > 2.00),
        "beats_random_5_5": bool(m1["sharpe"] > -0.88),
        "gcn_gt_mlp": bool(m1["sharpe"] > mlp["metrics_x1"]["sharpe"]),
    }
    return bool(all(checks.values())), checks
