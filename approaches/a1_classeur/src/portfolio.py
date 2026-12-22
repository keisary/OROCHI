"""Univers, portefeuilles et evaluation OOS pour A1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits

PROTO = {"train": 365, "test": 90, "embargo": 7}
STRESS = (1.0, 1.5, 2.0)


def eligibility(panel: pd.DataFrame, top: int = 50, min_history: int = 30,
                lookback: int = 30) -> pd.DataFrame:
    """Univers eligible OROCHI : top-N par volume quote median 30j, historique >= 30j.

    Regle identique a ``tools/run_baselines.py`` (reproduite ici, socle read-only).
    """
    from .features import pivot

    qv = pivot(panel, "quote_volume")
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= int(top)) & (hist >= int(min_history))
    return ok.fillna(False)


def oos_mask(n: int, train: int = PROTO["train"], test: int = PROTO["test"],
             embargo: int = PROTO["embargo"]) -> np.ndarray:
    m = np.zeros(int(n), dtype=bool)
    for _ts, _te, ss, se in purged_splits(n, train, test, embargo):
        m[ss:se] = True
    return m


def renorm(w: pd.DataFrame) -> pd.DataFrame:
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(den, axis=0).fillna(0.0)


def decile_weights(scores: pd.DataFrame, eligible: pd.DataFrame, decile: float = 0.1) -> pd.DataFrame:
    """Long top decile / short bottom decile par date, |w|=1, dollar-neutre (somme = 0).

    Les dates ou l'univers eligible a moins de 2 noms scorables restent a 0.
    """
    s = scores.where(eligible.reindex(index=scores.index, columns=scores.columns).fillna(False))
    w = pd.DataFrame(0.0, index=scores.index, columns=scores.columns)
    for ts in s.index:
        row = s.loc[ts].dropna()
        n = len(row)
        if n < 2:
            continue
        k = int(np.floor(float(decile) * n))
        k = max(1, min(k, n // 2))
        ranked = row.sort_values(kind="mergesort")
        longs = ranked.index[-k:]
        shorts = ranked.index[:k]
        w.loc[ts, longs] = 0.5 / k
        w.loc[ts, shorts] = -0.5 / k
    return w


def score_weights(scores: pd.DataFrame, eligible: pd.DataFrame) -> pd.DataFrame:
    """Variante w proportionnel au score : score demeane par date puis |w|=1."""
    s = scores.where(eligible.reindex(index=scores.index, columns=scores.columns).fillna(False))
    s = s.dropna(how="all").reindex(index=scores.index)
    s = s.sub(s.mean(axis=1), axis=0)
    return renorm(s.fillna(0.0))


def weights_from_scores(scores: pd.DataFrame, eligible: pd.DataFrame, mode: str = "decile") -> pd.DataFrame:
    if mode == "decile":
        return decile_weights(scores, eligible)
    if mode == "score":
        return score_weights(scores, eligible)
    raise ValueError(f"mode de poids inconnu: {mode}")


def evaluate_weights(w: pd.DataFrame, closes: pd.DataFrame, funding_daily: pd.DataFrame | None,
                     mask: np.ndarray, n_trials: int = 1,
                     mults: tuple[float, ...] = STRESS) -> dict:
    """Backtest OOS des poids (meme convention que tools/run_baselines.py)."""
    base = CostModel(taker_bps=5.0, slippage_bps=1.0)
    out: dict = {"sharpe_x1.0": None}
    first = True
    for mult in mults:
        res = run_panel_backtest(w, closes, base.scaled(mult), funding_daily=funding_daily,
                                 n_trials=n_trials)
        r = res["returns"][mask]
        m = summarize_metrics(r, weights=w[mask], n_trials=n_trials)
        out[f"sharpe_x{mult}"] = m["sharpe"]
        out[f"t_x{mult}"] = m["t_stat"]
        if first:
            out.update({"n_periods": m["n_periods"], "total_return": m["total_return"],
                        "max_drawdown": m["max_drawdown"], "dsr": m["dsr"],
                        "turnover": m.get("turnover", 0.0),
                        "sharpe": m["sharpe"], "t": m["t_stat"]})
            out["returns_oos"] = res["returns"][mask].copy()
            first = False
    return out
