"""Features causales et labels cross-sectionnels pour A1 « Le Classeur ».

Toutes les features sont construites en large (index = ts, colonnes = symbol)
et n'utilisent QUE des donnees <= t (aucun shift negatif cote features).
Le label ``fwd_ret_h`` est la seule quantite tournee vers le futur ; il n'est
utilise qu'a l'entrainement, jamais dans les features ni dans les poids.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MOM_WINDOWS = (1, 3, 7, 14, 30, 60, 90)
FUNDING_WINDOWS = (7, 30)
DATA_ROOT = "D:/OROCHI/data"
# Fin du developpement : le hold-out 2026-06-01 -> 2026-12-21 n'est JAMAIS touche ici.
DEV_CUTOFF = "2026-05-31"


# ----------------------------------------------------------------------------- data
def load_panel(store_root: str | Path = DATA_ROOT, drop_last: bool = True,
               cutoff: str | None = DEV_CUTOFF) -> pd.DataFrame:
    """Charge crypto_1d + funding_1d, exclut la derniere barre (jour en cours)
    et tronque au cutoff de developpement (2026-05-31, hold-out intact)."""
    from socle.data.store import PanelStore

    st = PanelStore(store_root)
    bars = st.read_panel("crypto_1d")
    try:
        fund = st.read_panel("funding_1d")
    except FileNotFoundError:
        fund = None
    if fund is not None and not fund.empty:
        fund = fund.rename(columns={"funding_rate": "funding"})
        bars = bars.merge(fund[["ts", "symbol", "funding"]], on=["ts", "symbol"], how="left")
    bars = bars.sort_values(["ts", "symbol"]).reset_index(drop=True)
    if drop_last and len(bars):
        # derniere barre du panel = journee en cours (incomplete) -> toujours exclue
        last = bars["ts"].max()
        bars = bars[bars["ts"] < last].reset_index(drop=True)
    if cutoff is not None:
        cut = pd.Timestamp(cutoff, tz="UTC")
        bars = bars[bars["ts"] <= cut].reset_index(drop=True)
    return bars


def pivot(panel: pd.DataFrame, col: str, agg: str = "last") -> pd.DataFrame:
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc=agg)
            .sort_index().astype(float))


# ----------------------------------------------------------------------------- features
def build_features(panel: pd.DataFrame, btc_symbol: str = "BTCUSDT") -> dict[str, pd.DataFrame]:
    """Construit les features (dict nom -> DataFrame large ts x symbol), causales.

    - momentum : ret_1, ret_3, ..., ret_90 = close.pct_change(k)
    - volatilite : vol_7, vol_30 (std des ret_1), range = (high-low)/close
    - activite : log_qv, qv_z30, taker_buy_ratio, log_trades
    - funding : fund_mean_7, fund_mean_30, fund_z_7, fund_prev (J-1)
    - age : jours depuis la premiere barre du symbole ; beta_btc (rolling 30)
    """
    close = pivot(panel, "close")
    high = pivot(panel, "high")
    low = pivot(panel, "low")
    vol = pivot(panel, "volume")
    qv = pivot(panel, "quote_volume")
    trades = pivot(panel, "trades")
    tbb = pivot(panel, "taker_buy_base")
    ret1 = close.pct_change()

    f: dict[str, pd.DataFrame] = {}
    for k in MOM_WINDOWS:
        f[f"ret_{k}"] = close.pct_change(k)

    f["vol_7"] = ret1.rolling(7, min_periods=7).std()
    f["vol_30"] = ret1.rolling(30, min_periods=30).std()
    f["range"] = (high - low) / close

    f["log_qv"] = np.log1p(qv.clip(lower=0.0))
    qv_mu = qv.rolling(30, min_periods=30).mean()
    qv_sd = qv.rolling(30, min_periods=30).std().replace(0.0, np.nan)
    f["qv_z30"] = (qv - qv_mu) / qv_sd
    f["taker_buy_ratio"] = tbb / vol.replace(0.0, np.nan)
    f["log_trades"] = np.log1p(trades.clip(lower=0.0))

    f["age"] = close.notna().cumsum().astype(float)

    if "funding" in panel.columns:
        fund = pivot(panel, "funding", agg="sum").reindex(index=close.index, columns=close.columns)
        fm7 = fund.rolling(7, min_periods=7).mean()
        fm30 = fund.rolling(30, min_periods=30).mean()
        fs7 = fund.rolling(7, min_periods=7).std().replace(0.0, np.nan)
        f["fund_mean_7"] = fm7
        f["fund_mean_30"] = fm30
        f["fund_z_7"] = (fund - fm7) / fs7
        f["fund_prev"] = fund.shift(1)
    else:
        for name in ("fund_mean_7", "fund_mean_30", "fund_z_7", "fund_prev"):
            f[name] = pd.DataFrame(np.nan, index=close.index, columns=close.columns)

    btc = ret1[btc_symbol] if btc_symbol in ret1.columns else ret1.iloc[:, 0]
    cov = ret1.rolling(30, min_periods=20).cov(btc)
    var = btc.rolling(30, min_periods=20).var().replace(0.0, np.nan)
    f["beta_btc"] = cov.div(var, axis=0)

    return f


def feature_names(features: dict[str, pd.DataFrame]) -> list[str]:
    return list(features)


def stack_features(features: dict[str, pd.DataFrame], mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Empile les features larges en long (index MultiIndex ts, symbol).

    Si ``mask`` est fourni (eligible ts x symbol), seules les lignes eligibles sont
    conservees (extraction numpy, pas de stack plein grille).
    """
    names = list(features)
    first = features[names[0]]
    index, columns = first.index, first.columns
    if mask is not None:
        m = (mask.reindex(index=index, columns=columns).fillna(False)
             .to_numpy(dtype=bool))
        rows, cols = np.nonzero(m)
        mi = pd.MultiIndex.from_arrays([index[rows], columns[cols]], names=["ts", "symbol"])
        data = {k: v.reindex(index=index, columns=columns).to_numpy(dtype=float)[rows, cols]
                for k, v in features.items()}
        df = pd.DataFrame(data, index=mi)
        return df.dropna(how="all")
    parts = {k: v.stack() for k, v in features.items()}
    df = pd.concat(parts, axis=1)
    df.index = df.index.set_names(["ts", "symbol"])
    return df


# ----------------------------------------------------------------------------- labels
def forward_returns(close: pd.DataFrame, h: int) -> pd.DataFrame:
    """fwd_ret_h = close[t+h]/close[t] - 1 (label uniquement, jamais une feature)."""
    h = int(h)
    if h < 1:
        raise ValueError("h doit etre >= 1")
    return close.shift(-h) / close - 1.0


def cross_sectional_rank(label: pd.DataFrame, eligible: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rang cross-sectionnel par date (pct, 0..1) parmi l'univers eligible."""
    lab = label.where(eligible) if eligible is not None else label
    return lab.rank(axis=1, ascending=True, pct=True)
