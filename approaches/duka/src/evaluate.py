"""Évaluation DUKA : sous-périodes, année par année, décomposition, seuils OBJECTIVE."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.metrics import max_drawdown, sharpe

SUBPERIODS = (
    ("2003-2008", "2003-05-04", "2008-12-31"),
    ("2009-2013", "2009-01-01", "2013-12-31"),
    ("2014-2018", "2014-01-01", "2018-12-31"),
)

THRESHOLDS = {
    "sharpe_net": 0.80,
    "t_stat": 2.0,
    "dsr": 0.95,
    "max_drawdown": 0.25,
    "sharpe_x2": 0.80,
    "turnover": 1.0,
}


def period_mask(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC")
    idx = pd.DatetimeIndex(index)
    return np.asarray((idx >= lo) & (idx <= hi))


def subperiod_metrics(net: pd.Series, weights: pd.DataFrame, n_trials: int = 1) -> dict:
    out = {}
    for name, start, end in SUBPERIODS:
        m = period_mask(net.index, start, end)
        r = net[m].dropna()
        out[name] = {
            "n": int(len(r)),
            "sharpe": float(sharpe(r, periods=252)) if len(r) > 2 else 0.0,
            "total_return": float((1.0 + r).prod() - 1.0) if len(r) else 0.0,
            "positive": bool(sharpe(r, periods=252) > 0) if len(r) > 2 else False,
        }
    return out


def yearly_metrics(net: pd.Series) -> dict:
    out = {}
    for yr, grp in net.groupby(net.index.year):
        out[str(int(yr))] = {
            "n": int(len(grp)),
            "sharpe": float(sharpe(grp, periods=252)),
            "total_return": float((1.0 + grp).prod() - 1.0),
        }
    return out


def decompose(net: pd.Series, gross: pd.Series, fees: pd.Series, weights: pd.DataFrame,
              mask=None) -> dict:
    if mask is None:
        mask = np.ones(len(net), dtype=bool)
    m = np.asarray(mask, dtype=bool)
    r, g, f = net[m], gross[m], fees[m]
    eq = (1.0 + r).cumprod()
    dd = eq / eq.cummax() - 1.0
    return {
        "n": int(len(r)),
        "ann_gross": float(g.mean() * 252),
        "ann_fees": float(f.mean() * 252),
        "ann_net": float(r.mean() * 252),
        "vol_ann": float(r.std(ddof=1) * np.sqrt(252)) if len(r) > 1 else 0.0,
        "sharpe_net": float(sharpe(r, 252)),
        "sharpe_gross": float(sharpe(g, 252)),
        "max_drawdown": float(min(0.0, dd.min())) if len(dd) else 0.0,
        "skew": float(r.skew()) if len(r) > 2 else 0.0,
        "kurt": float(r.kurt()) if len(r) > 3 else 0.0,
        "worst_day": float(r.min()) if len(r) else 0.0,
        "best_day": float(r.max()) if len(r) else 0.0,
        "avg_gross": float(weights[m].abs().sum(axis=1).mean()),
        "avg_long": float((weights[m] > 0).sum(axis=1).mean()),
        "avg_short": float((weights[m] < 0).sum(axis=1).mean()),
        "net_exposure": float(weights[m].sum(axis=1).mean()),
        "annual_fees_pct": float(f.mean() * 252 * 100),
    }


def check_thresholds(m: dict) -> dict:
    checks = {
        "sharpe_net>=0.8": bool(m.get("sharpe", 0.0) >= THRESHOLDS["sharpe_net"]),
        "t>=2": bool(m.get("t_stat", 0.0) >= THRESHOLDS["t_stat"]),
        "dsr>=0.95": bool(m.get("dsr", 0.0) >= THRESHOLDS["dsr"]),
        "maxDD<0.25": bool(m.get("max_drawdown", 1.0) < THRESHOLDS["max_drawdown"]),
        "sharpe_x2>=0.8": bool(m.get("sharpe_x2", 0.0) >= THRESHOLDS["sharpe_x2"]),
        "turnover<=1.0": bool(m.get("turnover", 9.0) <= THRESHOLDS["turnover"]),
    }
    return {"pass": bool(all(checks.values())), "checks": checks}
