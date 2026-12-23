"""Données et features brutes de l'approche A7 (Le Réseau).

Toutes les features sont strictement causales : à la date t elles n'utilisent que
des barres <= t (clôture de t incluse). La dernière barre (en cours) et le
hold-out final (>= 2026-06-01) sont exclus du panel avant tout calcul.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from socle.backtest.walkforward import purged_splits
from socle.data.store import PanelStore

DATA_ROOT = "D:/OROCHI/data"
HOLDOUT_START = "2026-06-01"
DEV_END = "2026-05-31"
TARGET_HORIZON = 7
PROTO = {"train": 365, "test": 90, "embargo": 7}
RAW_FEATURES = ("ret_1", "ret_5", "ret_30", "vol_30", "funding_7", "log_qv")


def load_panel(store_root: str = DATA_ROOT, holdout_start: str | None = HOLDOUT_START,
               drop_last: bool = True) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Charge crypto_1d + funding_1d, exclut la dernière barre et le hold-out final.

    Décision protocole : le panel est tronqué à ts <= 2026-05-31 (UTC) AVANT
    features / labels / splits / évaluation ; le hold-out (>= 2026-06-01) n'est
    jamais lu par A7 (l'orchestrateur l'ouvrira en Phase 3).
    """
    st = PanelStore(store_root)
    bars = st.read_panel("crypto_1d")
    try:
        fund = st.read_panel("funding_1d")
    except FileNotFoundError:
        fund = None
    if fund is not None and not fund.empty:
        fund = fund.rename(columns={"funding_rate": "funding"})
        bars = bars.merge(fund[["ts", "symbol", "funding"]], on=["ts", "symbol"], how="left")
    if "funding" not in bars.columns:
        bars["funding"] = np.nan
    dates = pd.to_datetime(sorted(bars["ts"].unique()), utc=True)
    if drop_last and len(dates):
        dates = dates[:-1]  # barre quotidienne en cours
    if holdout_start is not None:
        # équivalent strict à panel[panel["ts"] <= 2026-05-31 UTC]
        dates = dates[dates <= pd.Timestamp(holdout_start, tz="UTC") - pd.Timedelta(days=1)]
    bars = bars[bars["ts"].isin(dates)].reset_index(drop=True)
    return bars, pd.DatetimeIndex(dates)


def eligibility(panel: pd.DataFrame, top: int = 50, min_history: int = 30,
                lookback: int = 30) -> pd.DataFrame:
    """Univers éligible (règle de tools/run_baselines.py, reproduite à l'identique).

    Top-N par volume quote médian 30 j (rolling(30).median, min_periods=30),
    historique >= min_history jours ; poids renormalisés |w|=1 chaque jour ensuite.
    """
    qv = (panel.pivot_table(index="ts", columns="symbol", values="quote_volume", aggfunc="last")
          .sort_index())
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False)


def oos_mask(n: int, train: int = PROTO["train"], test: int = PROTO["test"],
             embargo: int = PROTO["embargo"]) -> np.ndarray:
    """Masque booléen de l'union des fenêtres test (walk-forward purgé)."""
    m = np.zeros(int(n), dtype=bool)
    for _ts, _te, ss, se in purged_splits(int(n), train, test, embargo):
        m[ss:se] = True
    return m


def wide_matrices(bars: pd.DataFrame, dates) -> dict:
    """Pivots larges (dates x symboles) alignés sur ``dates`` + features brutes."""
    dates = pd.DatetimeIndex(dates)

    def piv(col: str, agg: str = "last") -> pd.DataFrame:
        d = (bars.pivot_table(index="ts", columns="symbol", values=col, aggfunc=agg)
             .sort_index().reindex(dates))
        return d.astype(float)

    closes = piv("close")
    ret1 = closes.pct_change(1)
    funding = piv("funding")
    qv = piv("quote_volume")
    feats = {
        "ret_1": ret1,
        "ret_5": closes.pct_change(5),
        "ret_30": closes.pct_change(30),
        "vol_30": ret1.rolling(30, min_periods=30).std(),
        "funding_7": funding.rolling(7, min_periods=7).mean(),
        "log_qv": np.log1p(qv.clip(lower=0.0)),
    }
    return {
        "closes": closes,
        "features": feats,
        "funding_daily": piv("funding", agg="sum"),
        "symbols": list(closes.columns),
    }


def build_dataset(bars: pd.DataFrame, dates, *, top: int = 50, min_history: int = 30,
                  lookback: int = 30, corr_window: int = 30, corr_min_periods: int = 10,
                  target_horizon: int = TARGET_HORIZON, max_nodes: int = 50) -> dict:
    """Construit les tenseurs par date : X (T,N,F), C corr (T,N,N), mask, y, ymask.

    - X : features standardisées cross-sectionnellement (z-score par date, clip ±5),
      NaN -> 0 ; nœuds = top-50 éligibles du jour (paddés à max_nodes).
    - C : corrélation de Pearson des rendements 1 j sur ``corr_window`` jours
      terminés à t (strictement causal), diag 0.
    - y : cible = fwd_ret_{horizon} z-scorée cross-sectionnellement (clip ±3).
    """
    dates = pd.DatetimeIndex(dates)
    elig = eligibility(bars, top=top, min_history=min_history, lookback=lookback)
    elig = elig.reindex(dates).fillna(False)
    wm = wide_matrices(bars, dates)
    symbols = wm["symbols"]
    elig = elig.reindex(columns=symbols, fill_value=False)
    fwd = wm["closes"].shift(-int(target_horizon)) / wm["closes"] - 1.0

    feat_np = [wm["features"][name].to_numpy(dtype=float) for name in RAW_FEATURES]
    ret_np = wm["features"]["ret_1"].to_numpy(dtype=float)
    fwd_np = fwd.to_numpy(dtype=float)
    elig_np = elig.to_numpy(dtype=bool)
    T, S = elig_np.shape
    N = int(max_nodes)
    F = len(RAW_FEATURES)

    X = np.zeros((T, N, F), dtype=np.float32)
    C = np.zeros((T, N, N), dtype=np.float32)
    mask = np.zeros((T, N), dtype=bool)
    y = np.zeros((T, N), dtype=np.float32)
    ymask = np.zeros((T, N), dtype=bool)
    sym_idx = np.full((T, N), -1, dtype=np.int16)
    n_nodes = np.zeros(T, dtype=np.int16)

    for i in range(T):
        sel = np.flatnonzero(elig_np[i])
        if sel.size > N:
            sel = sel[:N]
        n = int(sel.size)
        n_nodes[i] = n
        if n == 0:
            continue
        sym_idx[i, :n] = sel.astype(np.int16)
        mask[i, :n] = True

        # features brutes du jour, puis z-score cross-sectionnel (gère les NaN sans warning)
        xr = np.column_stack([fa[i, sel] for fa in feat_np])  # (n, F)
        valid = np.isfinite(xr)
        cnt = valid.sum(axis=0)
        mu = np.where(cnt > 0, np.where(valid, xr, 0.0).sum(axis=0) / np.maximum(cnt, 1), 0.0)
        var = np.where(cnt > 0,
                       (np.where(valid, (xr - mu) ** 2, 0.0)).sum(axis=0) / np.maximum(cnt, 1), 0.0)
        sd = np.sqrt(var)
        sd = np.where(sd > 1e-12, sd, 1.0)
        z = (xr - mu) / sd
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        X[i, :n] = np.clip(z, -5.0, 5.0)

        # corrélation roulante des rendements sur [i-corr_window+1, i]
        lo = max(0, i - int(corr_window) + 1)
        rw = ret_np[lo:i + 1][:, sel]
        if rw.shape[0] >= corr_min_periods:
            with np.errstate(invalid="ignore", divide="ignore"):
                cm = pd.DataFrame(rw).corr(min_periods=corr_min_periods).to_numpy(dtype=float)
            cm = np.nan_to_num(cm, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(cm, 0.0)
            C[i, :n, :n] = cm.astype(np.float32)

        # cible fwd_ret_horizon, z-score cross-sectionnel
        fv = fwd_np[i, sel]
        good = np.isfinite(fv)
        if good.sum() >= 3:
            m = float(fv[good].mean())
            s = float(fv[good].std())
            if s > 1e-12:
                zt = np.zeros(n, dtype=float)
                zt[good] = np.clip((fv[good] - m) / s, -3.0, 3.0)
                y[i, :n] = zt.astype(np.float32)
                ymask[i, :n] = good

    return {
        "dates": dates,
        "symbols": symbols,
        "X": X,
        "C": C,
        "mask": mask,
        "y": y,
        "ymask": ymask,
        "sym_idx": sym_idx,
        "n_nodes": n_nodes,
        "closes": wm["closes"],
        "funding_daily": wm["funding_daily"],
        "elig": elig,
        "feature_names": list(RAW_FEATURES),
        "target_horizon": int(target_horizon),
    }
