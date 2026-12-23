"""DUKA1H — agrégation au jour UTC, métriques du juge, sous-périodes, nested WF."""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.metrics import sharpe, summarize_metrics
from socle.backtest.walkforward import purged_splits

from .config import CAL_DAYS, N_TRIALS_TOTAL, PERIODS_PER_YEAR, SUBPERIODS, THRESHOLDS
from .costs import hourly_cost
from .data import WidePanel


def utc_day_index(ts: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(ts.tz_convert("UTC").date).tz_localize("UTC")


def daily_sum(hourly: pd.Series, ts: pd.DatetimeIndex) -> pd.Series:
    """Somme des rendements horaires par jour UTC, sur les 2 192 jours calendaires."""
    s = hourly.groupby(utc_day_index(ts)).sum()
    return s.reindex(CAL_DAYS, fill_value=0.0)


def _pair(weights):
    if isinstance(weights, tuple):
        return weights
    return (weights, weights)


def gross_hourly(weights, wide: WidePanel) -> pd.Series:
    """P&L brut horaire (sans coûts) pour un poids ou une paire (Wg, Wi)."""
    wg, wi = _pair(weights)
    cols = list(wi.columns)
    wg = wg[cols].fillna(0.0).astype(float)
    wi = wi[cols].fillna(0.0).astype(float)
    prev_close = wide.close_ff[cols].shift(1)
    op = wide.open_[cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = (op / prev_close - 1.0)
        intra = (wide.close_ff[cols] / op - 1.0)
    gap = gap.where(np.isfinite(gap), 0.0)
    intra = intra.where(np.isfinite(intra), 0.0)
    return (wg * gap).sum(axis=1) + (wi * intra).sum(axis=1)


def compute_pnl(weights, wide: WidePanel, cost_bps: pd.Series, mult: float = 1.0) -> dict:
    """P&L horaire deux couches (gap + corps de barre) -> quotidien + turnover.

    ``weights`` = DataFrame w (Wg = Wi = w) ou tuple (Wg, Wi).
    """
    wg, wi = _pair(weights)
    cols = list(wi.columns)
    wg = wg[cols].fillna(0.0).astype(float)
    wi = wi[cols].fillna(0.0).astype(float)
    prev_close = wide.close_ff[cols].shift(1)
    op = wide.open_[cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = (op / prev_close - 1.0)
        intra = (wide.close_ff[cols] / op - 1.0)
    gap = gap.where(np.isfinite(gap), 0.0)
    intra = intra.where(np.isfinite(intra), 0.0)
    gross_h = (wg * gap).sum(axis=1) + (wi * intra).sum(axis=1)

    # turnover : trade close(h-1)->open(h) = |Wg_h - Wi_{h-1}| ; trade à l'open = |Wi_h - Wg_h|
    d_open = (wg - wi.shift(1)).abs()
    d_open.iloc[0] = wg.iloc[0].abs()
    d_in = (wi - wg).abs()
    c = cost_bps.reindex(cols).astype(float) * float(mult)
    if c.isna().any():
        missing = list(c.index[c.isna()])
        raise ValueError(f"coût manquant pour {missing[:5]}")
    cost_h = (d_open * c.to_numpy()[None, :] + d_in * c.to_numpy()[None, :]).sum(axis=1) / 1e4
    net_h = gross_h - cost_h
    turnover_h = d_open.sum(axis=1) + d_in.sum(axis=1)
    return {
        "daily_gross": daily_sum(gross_h, wide.ts),
        "daily_cost": daily_sum(cost_h, wide.ts),
        "daily_net": daily_sum(net_h, wide.ts),
        "turnover_day": daily_sum(turnover_h, wide.ts),
        "gross_h": gross_h,
        "cost_h": cost_h,
    }


def subperiod_stats(daily: pd.Series) -> dict:
    out = {}
    for name, lo, hi in SUBPERIODS:
        lo_t = pd.Timestamp(lo, tz="UTC")
        hi_t = pd.Timestamp(hi, tz="UTC")
        r = daily.loc[(daily.index >= lo_t) & (daily.index <= hi_t)].dropna()
        sh = float(sharpe(r, periods=PERIODS_PER_YEAR)) if len(r) > 2 else 0.0
        out[name] = {
            "n": int(len(r)),
            "sharpe": sh,
            "total_return": float((1.0 + r).prod() - 1.0) if len(r) else 0.0,
            "positive": bool(sh > 0.0),
        }
    return out


def yearly_stats(daily: pd.Series) -> dict:
    out = {}
    idx = pd.DatetimeIndex(daily.index)
    for yr, grp in daily.groupby(idx.year):
        out[str(int(yr))] = {
            "n": int(len(grp)),
            "sharpe": float(sharpe(grp, periods=PERIODS_PER_YEAR)),
            "total_return": float((1.0 + grp).prod() - 1.0),
        }
    return out


def summarize(daily_net: pd.Series, turnover_day: pd.Series | None = None,
              daily_gross: pd.Series | None = None, daily_cost: pd.Series | None = None,
              n_trials: int = N_TRIALS_TOTAL) -> dict:
    m = summarize_metrics(daily_net, weights=None, n_trials=n_trials, periods=PERIODS_PER_YEAR)
    out = {
        "n_periods": int(m["n_periods"]),
        "sharpe": float(m["sharpe"]),
        "t_stat": float(m["t_stat"]),
        "dsr": float(m["dsr"]),
        "max_drawdown": float(m["max_drawdown"]),
        "total_return": float(m["total_return"]),
        "n_trials": int(n_trials),
    }
    if turnover_day is not None:
        out["turnover"] = float(turnover_day.mean())
    if daily_gross is not None:
        out["sharpe_gross"] = float(sharpe(daily_gross, periods=PERIODS_PER_YEAR))
        out["ann_gross"] = float(daily_gross.mean() * PERIODS_PER_YEAR)
    if daily_cost is not None:
        out["ann_cost"] = float(daily_cost.mean() * PERIODS_PER_YEAR)
    if daily_gross is not None and daily_cost is not None and out.get("ann_cost", 0) > 0:
        out["breakeven_cost_mult"] = float(out["ann_gross"] / out["ann_cost"])
    out["subperiods"] = subperiod_stats(daily_net)
    out["positive_subperiods"] = int(sum(v["positive"] for v in out["subperiods"].values()))
    out["yearly"] = yearly_stats(daily_net)
    return out


def check_thresholds(m: dict, sharpe_baselines: tuple[float, ...] = ()) -> dict:
    checks = {
        "sharpe>=0.8": bool(m.get("sharpe", 0.0) >= THRESHOLDS["sharpe"]),
        "t>=2": bool(m.get("t_stat", 0.0) >= THRESHOLDS["t_stat"]),
        "dsr>=0.95": bool(m.get("dsr", 0.0) >= THRESHOLDS["dsr"]),
        "maxDD<0.25": bool(m.get("max_drawdown", 1.0) < THRESHOLDS["max_drawdown"]),
        "sharpe_x2>=0.8": bool(m.get("sharpe_x2", 0.0) >= THRESHOLDS["sharpe_x2"]),
        "turnover<=1.0": bool(m.get("turnover", 9.0) <= THRESHOLDS["turnover"]),
        ">=2/3 subperiods": bool(m.get("positive_subperiods", 0) >= 2),
    }
    if sharpe_baselines:
        checks["bat_baselines"] = bool(all(m.get("sharpe", 0.0) > b for b in sharpe_baselines))
    return {"pass": bool(all(checks.values())), "checks": checks}


def nested_select(daily: dict[str, pd.Series], turnover: dict[str, pd.Series],
                  train: int = 252, test: int = 63, embargo: int = 0) -> dict:
    """Sélection nested walk-forward : choix (Sharpe train max) dans le train, appliqué au test.

    Retourne la série nette splicée (NaN avant le premier test), le turnover splicé,
    les choix et la période OOS.
    """
    names = list(daily)
    n = len(daily[names[0]])
    mat = np.vstack([daily[k].to_numpy(float) for k in names])
    tmat = np.vstack([turnover[k].to_numpy(float) for k in names])
    spliced = np.full(n, np.nan)
    tspliced = np.full(n, np.nan)
    choices = []
    for tr_s, tr_e, te_s, te_e in purged_splits(n, train, test, embargo):
        tr = mat[:, tr_s:tr_e]
        mu = tr.mean(axis=1)
        sd = tr.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sr = np.where(sd > 0, mu / sd, -np.inf)
        j = int(np.argmax(sr))
        spliced[te_s:te_e] = mat[j, te_s:te_e]
        tspliced[te_s:te_e] = tmat[j, te_s:te_e]
        choices.append({"config": names[j], "test_start": int(te_s), "test_end": int(te_e)})
    first = int(np.where(np.isfinite(spliced))[0][0]) if np.isfinite(spliced).any() else n
    ser = pd.Series(spliced, index=daily[names[0]].index)
    tser = pd.Series(tspliced, index=daily[names[0]].index)
    return {
        "daily": ser.iloc[first:].fillna(0.0),
        "turnover": tser.iloc[first:].fillna(0.0),
        "choices": choices,
        "oos_start": str(ser.index[first].date()) if first < n else None,
        "n_oos_days": int(n - first),
        "counts": {k: sum(1 for c in choices if c["config"] == k) for k in names},
    }
