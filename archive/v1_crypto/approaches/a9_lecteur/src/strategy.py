"""Univers, signaux, poids et évaluation walk-forward purgée (protocole OROCHI).

Reproduit la règle du juge (``tools/run_baselines.py``) :
- univers = top 50 par volume quote médian 30 j (rank <= 50) et historique >= 30 j ;
- poids renormalisés |w| = 1 chaque jour ;
- coûts taker 5 bps + slippage 1 bp + funding journalier ;
- walk-forward purgé train 365 / test 90 / embargo 7 ;
- hold-out final 2026-06-01 -> 2026-12-21 exclu : panel tronqué à 2026-05-31.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from socle.backtest.costs import CostModel
from socle.backtest.engine import run_panel_backtest
from socle.backtest.metrics import summarize_metrics
from socle.backtest.walkforward import purged_splits
from socle.data.store import PanelStore

TRAIN = 365
TEST = 90
EMBARGO = 7
TOP = 50
MIN_HISTORY = 30
LOOKBACK = 30
DEV_CUTOFF = "2026-05-31"
DEFAULT_STORE = "D:/OROCHI/data"
COST = CostModel(taker_bps=5.0, slippage_bps=1.0)


def load_panel(store_root: str = DEFAULT_STORE) -> pd.DataFrame:
    """Charge crypto_1d + funding_1d (chemins absolus) comme run_baselines."""
    st = PanelStore(store_root)
    bars = st.read_panel("crypto_1d")
    bars["ts"] = pd.to_datetime(bars["ts"], utc=True)
    try:
        fund = st.read_panel("funding_1d")
    except FileNotFoundError:
        fund = None
    if fund is not None and not fund.empty:
        fund = fund.rename(columns={"funding_rate": "funding"})
        fund["ts"] = pd.to_datetime(fund["ts"], utc=True)
        bars = bars.merge(fund[["ts", "symbol", "funding"]], on=["ts", "symbol"], how="left")
    return bars


def truncate_dev(panel: pd.DataFrame, cutoff: str = DEV_CUTOFF) -> pd.DataFrame:
    """Tronque le panel au 2026-05-31 inclus : le hold-out n'est jamais lu."""
    ts = pd.to_datetime(panel["ts"], utc=True)
    cut = pd.Timestamp(cutoff, tz="UTC")
    return panel.loc[ts <= cut].reset_index(drop=True)


def pivot_closes(panel: pd.DataFrame) -> pd.DataFrame:
    return (panel.pivot_table(index="ts", columns="symbol", values="close", aggfunc="last")
            .sort_index().astype(float))


def pivot_funding(panel: pd.DataFrame) -> pd.DataFrame | None:
    if "funding" not in panel.columns:
        return None
    return (panel.pivot_table(index="ts", columns="symbol", values="funding", aggfunc="sum")
            .sort_index().astype(float))


def eligibility(panel: pd.DataFrame, top: int = TOP, min_history: int = MIN_HISTORY,
                lookback: int = LOOKBACK) -> pd.DataFrame:
    """Univers éligible: top-N par volume quote médian 30 j, historique >= min_history."""
    qv = panel.pivot_table(index="ts", columns="symbol", values="quote_volume",
                           aggfunc="last").sort_index()
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False).astype(bool)


def _renorm(w: pd.DataFrame) -> pd.DataFrame:
    den = w.abs().sum(axis=1).replace(0.0, np.nan)
    return w.div(den, axis=0).fillna(0.0)


def oos_mask(n: int, train: int = TRAIN, test: int = TEST,
             embargo: int = EMBARGO) -> np.ndarray:
    mask = np.zeros(int(n), dtype=bool)
    for _ts, _te, ss, se in purged_splits(int(n), train, test, embargo):
        mask[ss:se] = True
    return mask


def regime_signal(z: pd.Series, mode: str = "long_only", threshold: float = 0.0) -> pd.Series:
    """Signal global {-1, 0, +1} depuis un z-score de sentiment.

    ``long_only`` : +1 si z > threshold, sinon 0 (cash).
    ``long_short`` : +1 si z > threshold, -1 si z < -threshold, sinon 0.
    """
    z = pd.Series(z, dtype="float64")
    th = float(threshold)
    sig = pd.Series(0.0, index=z.index)
    if mode == "long_only":
        sig[z > th] = 1.0
    elif mode == "long_short":
        sig[z > th] = 1.0
        sig[z < -th] = -1.0
    else:
        raise ValueError(f"mode inconnu: {mode!r}")
    return sig


def level_signal(level: pd.Series, low: float = 25.0, high: float = 75.0) -> pd.Series:
    """Signal contrarien sur le niveau brut Fear & Greed : +1 si < low, -1 si > high."""
    level = pd.Series(level, dtype="float64")
    sig = pd.Series(0.0, index=level.index)
    sig[level < float(low)] = 1.0
    sig[level > float(high)] = -1.0
    return sig


def signed_basket_weights(signal: pd.Series, elig: pd.DataFrame) -> pd.DataFrame:
    """Poids paniers : chaque actif éligible reçoit ±1/n_actifs, |w| = 1 les jours actifs."""
    e = elig.fillna(False).astype(float)
    s = pd.Series(signal, dtype="float64").reindex(e.index).fillna(0.0).clip(-1.0, 1.0)
    w = e.mul(s, axis=0)
    return _renorm(w)


def basket_forward_return(closes: pd.DataFrame, elig: pd.DataFrame) -> pd.Series:
    """Rendement égal-pondéré du panier éligible t -> t+1 (label du modèle)."""
    rets = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan)
    e = elig.reindex(index=closes.index, columns=closes.columns).fillna(False).astype(float)
    n = e.sum(axis=1).replace(0.0, np.nan)
    return (rets * e).sum(axis=1) / n


def walkforward_logistic_signal(features: pd.DataFrame, closes: pd.DataFrame,
                                elig: pd.DataFrame, train: int = TRAIN, test: int = TEST,
                                embargo: int = EMBARGO, entry: float = 0.55,
                                exit_: float = 0.45, C: float = 1.0) -> pd.Series:
    """Modèle logistique walk-forward purgé prédisant le signe du rendement du panier.

    À chaque fold : fit sur les features/labels du train (le dernier jour de train
    exige le close du jour suivant, on s'arrête donc à train_end - 2), prédiction
    sur le test ; signal +1 si p >= entry, -1 si p <= exit_, sinon 0.
    """
    X = features.reindex(closes.index).astype(float)
    fwd = basket_forward_return(closes, elig)
    y = (fwd > 0).astype(float).where(fwd.notna())
    signal = pd.Series(0.0, index=closes.index)
    n = len(closes)
    for tr_start, tr_end, te_start, te_end in purged_splits(n, train, test, embargo):
        stop = max(tr_start, tr_end - 1)
        tr_y = y.iloc[tr_start:stop]
        tr_x = X.iloc[tr_start:stop]
        ok = tr_y.notna() & tr_x.notna().all(axis=1)
        if int(ok.sum()) < 30 or tr_y.loc[ok].nunique() < 2:
            continue
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(alpha=1.0 / float(C), max_iter=1000,
                                                 solver="lbfgs"))
        model.fit(tr_x.loc[ok], tr_y.loc[ok].astype(int))
        te_x = X.iloc[te_start:te_end]
        ok_te = te_x.notna().all(axis=1)
        if not bool(ok_te.any()):
            continue
        proba = model.predict_proba(te_x.loc[ok_te])[:, 1]
        sig = np.where(proba >= float(entry), 1.0, np.where(proba <= float(exit_), -1.0, 0.0))
        signal.loc[te_x.index[ok_te]] = sig
    return signal


def evaluate_weights(weights: pd.DataFrame, closes: pd.DataFrame, funding: pd.DataFrame | None,
                     mask: np.ndarray, n_trials: int, cost: CostModel = COST,
                     periods: int = 365) -> dict:
    """Backtest net (coûts + funding) sur l'OOS de développement, stress coûts x2."""
    res = run_panel_backtest(weights, closes, cost, funding_daily=funding)
    r = res["returns"][mask]
    m = summarize_metrics(r, weights=weights[mask], n_trials=n_trials, periods=periods)
    res2 = run_panel_backtest(weights, closes, cost.scaled(2.0), funding_daily=funding)
    r2 = res2["returns"][mask]
    m2 = summarize_metrics(r2, weights=weights[mask], n_trials=n_trials, periods=periods)
    return {
        "n_periods": int(m["n_periods"]),
        "sharpe_oos": float(m["sharpe"]),
        "t": float(m["t_stat"]),
        "dsr": float(m["dsr"]),
        "max_dd": float(m["max_drawdown"]),
        "total_return": float(m["total_return"]),
        "turnover": float(m.get("turnover", float("nan"))),
        "sharpe_x2": float(m2["sharpe"]),
        "t_x2": float(m2["t_stat"]),
    }


def passes_all_thresholds(m: dict, tsmom_sharpe: float = 0.80, tsmom_t: float = 2.00) -> bool:
    """Seuils de survie COMMON (stricte supériorité sur tsmom_30 S0)."""
    return bool(
        m["sharpe_oos"] >= 0.8
        and m["t"] >= 2.0
        and m["dsr"] >= 0.95
        and m["max_dd"] < 0.25
        and m["sharpe_x2"] >= 0.8
        and m["sharpe_oos"] > tsmom_sharpe
        and m["t"] > tsmom_t
    )
