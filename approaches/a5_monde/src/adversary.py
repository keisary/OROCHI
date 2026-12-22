"""Stress adversaire A5 (E04) : scenarios synthetiques conditionnes par regime ou
tsmom_30 et carry_7 perdent le plus.

Pour chaque regime, on echantillonne ``n_scenarios`` trajectoires de
``n_blocks * window`` jours (30 j de burn-in + 90 j d'evaluation) depuis le monde
synthetique (WGAN + funding bootstrap, ou bootstrap joint), puis on evalue les
baselines du socle (memes regles que S0, couts 6 bps) sur chaque scenario.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.metrics import max_drawdown, sharpe
from socle.baselines.rules import carry, tsmom

from . import generator as G
from .trading import backtest_weights

BURN_IN = 30
HORIZON = 90
N_BLOCKS = (BURN_IN + HORIZON) // 20  # 6 blocs de 20 j = 120 j


def world_panel(rets: np.ndarray, funding: np.ndarray, columns) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trajectoire synthetique -> (panel long avec close/funding, closes larges)."""
    t, a = rets.shape
    dates = pd.date_range("2000-01-01", periods=t, freq="D", tz="UTC")
    closes = (1.0 + rets).cumprod(axis=0)
    panel = pd.DataFrame({
        "ts": np.repeat(dates.values, a),
        "symbol": np.tile(np.asarray(columns, dtype=object), t),
        "close": closes.reshape(-1),
        "funding": funding.reshape(-1),
        "quote_volume": 1.0,
    })
    close_df = pd.DataFrame(closes, index=dates, columns=columns)
    fund_df = pd.DataFrame(funding, index=dates, columns=columns)
    return panel, close_df


def baseline_weights_world(panel: pd.DataFrame, close_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Poids tsmom_30 et carry_7 calcules par les regles du socle sur le monde."""
    out = {}
    for name, fn in (("tsmom_30", lambda p: tsmom(p, 30)), ("carry_7", lambda p: carry(p, 7))):
        w = fn(panel).reindex(index=close_df.index, columns=close_df.columns).fillna(0.0)
        out[name] = w
    return out


def scenario_metrics(rets: np.ndarray, funding: np.ndarray, columns,
                     cost: CostModel | None = None) -> dict:
    """Evalue tsmom_30 et carry_7 sur un scenario (120 j : 30 burn-in + 90 eval)."""
    cost = cost or CostModel(taker_bps=5.0, slippage_bps=1.0)
    panel, close_df = world_panel(rets, funding, columns)
    fund_df = pd.DataFrame(funding, index=close_df.index, columns=close_df.columns)
    ws = baseline_weights_world(panel, close_df)
    res = {}
    for name, w in ws.items():
        bt = backtest_weights(w, close_df, fund_df, cost)
        r = bt["returns"].iloc[BURN_IN:BURN_IN + HORIZON]
        eq = (1.0 + r).cumprod()
        res[name] = {
            "sharpe": float(sharpe(r, periods=365)),
            "total_return": float(eq.iloc[-1] - 1.0) if len(eq) else 0.0,
            "max_drawdown": float(max_drawdown(eq)) if len(eq) > 1 else 0.0,
            "turnover": float(bt["turnover"].iloc[BURN_IN + 1:BURN_IN + HORIZON].mean()),
        }
    return res


def summarize_scenarios(rows: list[dict]) -> dict:
    """Agrege une liste de resultats de scenario (par baseline)."""
    out = {}
    for name in ("tsmom_30", "carry_7"):
        sh = np.array([r[name]["sharpe"] for r in rows], dtype=float)
        tr = np.array([r[name]["total_return"] for r in rows], dtype=float)
        dd = np.array([r[name]["max_drawdown"] for r in rows], dtype=float)
        out[name] = {
            "n_scenarios": int(len(sh)),
            "sharpe_mean": float(sh.mean()),
            "sharpe_median": float(np.median(sh)),
            "sharpe_p05": float(np.percentile(sh, 5)),
            "sharpe_min": float(sh.min()),
            "sharpe_frac_neg": float((sh < 0).mean()),
            "ret_mean": float(tr.mean()),
            "ret_p05": float(np.percentile(tr, 5)),
            "ret_min": float(tr.min()),
            "ret_frac_neg": float((tr < 0).mean()),
            "maxdd_mean": float(dd.mean()),
            "maxdd_p95": float(np.percentile(dd, 95)),
            "maxdd_max": float(dd.max()),
        }
    return out


def run_adversary(boot: G.ConditionalBlockBootstrap, kind: str = "bootstrap",
                  gen=None, n_scenarios: int = 40, seed: int = 0,
                  n_blocks: int = N_BLOCKS) -> dict:
    """Stress par regime : distribution des metriques tsmom_30 / carry_7."""
    out = {"kind": kind, "n_scenarios_per_regime": int(n_scenarios),
           "n_blocks": int(n_blocks), "burn_in": BURN_IN, "horizon": HORIZON, "regimes": {}}
    pooled = []
    for r in boot.available_regimes():
        rows = []
        if kind in ("wgan", "ddpm", "ddpm_pca", "regime_ddpm") and gen is not None:
            # production par lot : n_scenarios * n_blocks blocs pour ce regime
            blocks = G.sample_model_windows(kind, gen, r, int(n_scenarios) * int(n_blocks),
                                            seed=seed * 977 + r * 131)
            for k in range(int(n_scenarios)):
                rb = blocks[k * int(n_blocks):(k + 1) * int(n_blocks)]
                rets = rb.reshape(-1, rb.shape[-1])
                rng = np.random.default_rng(seed + 1000 * r + k)
                fs = [boot.sample_block(r, rng)[1] for _ in range(int(n_blocks))]
                fund = np.concatenate(fs, axis=0)
                rows.append(scenario_metrics(rets, fund, boot.columns))
        else:
            for k in range(int(n_scenarios)):
                s = seed + 1000 * r + k
                rets, fund = boot.sample_scenario(r, n_blocks, seed=s)
                rows.append(scenario_metrics(rets, fund, boot.columns))
        pooled.extend(rows)
        out["regimes"][str(r)] = summarize_scenarios(rows)
    out["pooled"] = summarize_scenarios(pooled)
    reg_sum = out["regimes"]
    for name in ("tsmom_30", "carry_7"):
        worst = min(reg_sum, key=lambda rr: reg_sum[rr][name]["sharpe_mean"])
        out.setdefault("worst_regime", {})[name] = {
            "regime": int(worst), "sharpe_mean": reg_sum[worst][name]["sharpe_mean"],
            "sharpe_p05": reg_sum[worst][name]["sharpe_p05"],
            "maxdd_p95": reg_sum[worst][name]["maxdd_p95"],
        }
    return out
