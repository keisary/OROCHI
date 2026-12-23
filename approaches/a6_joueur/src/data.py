"""Donnees, univers eligible et features cross-sectionnelles A6.

Regles reprises de ``tools/run_baselines.py`` (S0) :
- panel crypto_1d + funding_1d fusionnes (funding journalier) ;
- derniere barre en cours exclue, hold-out 2026-06-01 -> 2026-12-21 JAMAIS lu
  (troncature dure a ts <= 2026-05-31) ;
- univers eligible = top 50 par volume quote median 30 j, historique >= 30 j.

Toutes les features a la date t n'utilisent que des informations <= t
(fenetres glissantes retrospectives + normalisation cross-section a la meme date).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from socle.data.store import PanelStore

DATA_ROOT = "D:/OROCHI/data"
CUTOFF = pd.Timestamp("2026-05-31 00:00:00", tz="UTC")
HOLDOUT_START = pd.Timestamp("2026-06-01 00:00:00", tz="UTC")

FEATURE_NAMES = (
    "ret1", "ret3", "ret7", "ret30", "vol7", "vol30",
    "funding_z", "taker_z", "qv_z",
)
N_FEATURES = len(FEATURE_NAMES)

TOP_N = 50
MIN_HISTORY = 30
LOOKBACK = 30
PROTO = {"train": 365, "test": 90, "embargo": 7}

COST_BPS = 6.0           # taker 5 bps + slippage 1 bp
RISK_AVERSION = 1.0      # r - lambda * r^2  (~ log-utilite au 2e ordre)


def load_panel(root: str = DATA_ROOT, cutoff: pd.Timestamp = CUTOFF) -> pd.DataFrame:
    """Charge crypto_1d + funding_1d, tronque au 2026-05-31 inclus (avant hold-out)."""
    st = PanelStore(root)
    bars = st.read_panel("crypto_1d")
    fund = st.read_panel("funding_1d").rename(columns={"funding_rate": "funding"})
    bars = bars.merge(fund[["ts", "symbol", "funding"]], on=["ts", "symbol"], how="left")
    ts = pd.to_datetime(bars["ts"], utc=True)
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    bars = bars.loc[ts <= cutoff].reset_index(drop=True)
    return bars


def _pivot(panel: pd.DataFrame, col: str, aggfunc: str = "last") -> pd.DataFrame:
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc=aggfunc)
            .sort_index().astype(float))


def eligibility(panel: pd.DataFrame, top: int = TOP_N, min_history: int = MIN_HISTORY,
                lookback: int = LOOKBACK) -> pd.DataFrame:
    """Univers eligible : top-N par volume quote median lookback j, historique >= min_history.

    Copie exacte de la regle de ``tools/run_baselines.py`` (S0).
    """
    qv = _pivot(panel, "quote_volume")
    med = qv.rolling(int(lookback), min_periods=int(lookback)).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= int(top)) & (hist >= int(min_history))
    return ok.fillna(False).astype(bool)


def cross_sectional_z(df: pd.DataFrame, elig: pd.DataFrame, clip: float = 5.0) -> pd.DataFrame:
    """Z-score cross-sectionnel par date sur l'univers eligible, borne a +-clip, 0 hors univers."""
    e = elig.reindex(index=df.index, columns=df.columns).fillna(False).astype(bool)
    x = df.where(e)
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0).replace(0.0, np.nan)
    z = x.sub(mu, axis=0).div(sd, axis=0)
    z = z.replace([np.inf, -np.inf], np.nan).clip(-clip, clip)
    return z.fillna(0.0).where(e, 0.0)


def compute_feature_frames(panel: pd.DataFrame, elig: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Frames de features brutes (non normalisees) indexees dates x symboles."""
    close = _pivot(panel, "close")
    volume = _pivot(panel, "volume")
    qv = _pivot(panel, "quote_volume")
    tb = _pivot(panel, "taker_buy_base")
    funding = _pivot(panel, "funding").reindex(index=close.index, columns=close.columns)

    ret1 = close / close.shift(1) - 1.0
    frames = {
        "ret1": ret1,
        "ret3": close / close.shift(3) - 1.0,
        "ret7": close / close.shift(7) - 1.0,
        "ret30": close / close.shift(30) - 1.0,
        "vol7": ret1.rolling(7, min_periods=7).std(ddof=1),
        "vol30": ret1.rolling(30, min_periods=30).std(ddof=1),
        "funding": funding.fillna(0.0),
        "taker": (tb / volume.where(volume > 0)).clip(0.0, 1.0),
        "qv": qv,
    }
    frames["vol7"] = np.log(frames["vol7"].clip(lower=1e-8))
    frames["vol30"] = np.log(frames["vol30"].clip(lower=1e-8))
    frames["qv"] = np.log1p(frames["qv"].clip(lower=0.0))
    return frames


@dataclass
class Dataset:
    dates: pd.DatetimeIndex
    symbols: list[str]
    features: np.ndarray   # [T, N, F] float32, normalisees cross-section, 0 hors univers
    closes: np.ndarray     # [T, N] float64
    ret_next: np.ndarray   # [T, N] close[t+1]/close[t]-1 ; derniere ligne = 0 (pas de hold-out)
    funding: np.ndarray    # [T, N] float64 funding journalier (0 si absent)
    elig: np.ndarray       # [T, N] bool


def build_dataset(panel: pd.DataFrame, top: int = TOP_N, min_history: int = MIN_HISTORY,
                  lookback: int = LOOKBACK) -> Dataset:
    """Construit les tenseurs A6 a partir du panel (deja tronque <= cutoff)."""
    elig = eligibility(panel, top=top, min_history=min_history, lookback=lookback)
    keep = elig.columns[elig.any(axis=0).to_numpy()]
    elig = elig[keep]
    frames = compute_feature_frames(panel, elig)
    frames = {k: v.reindex(index=elig.index, columns=keep) for k, v in frames.items()}

    z = {}
    for name in ("ret1", "ret3", "ret7", "ret30", "vol7", "vol30", "funding", "taker", "qv"):
        z[name] = cross_sectional_z(frames[name], elig)

    feat_names = ("ret1", "ret3", "ret7", "ret30", "vol7", "vol30", "funding", "taker", "qv")
    features = np.stack([z[n].to_numpy(dtype=np.float32) for n in feat_names], axis=-1)

    close = _pivot(panel, "close").reindex(index=elig.index, columns=keep).astype(float)
    ret_next = (close.shift(-1) / close - 1.0).replace([np.inf, -np.inf], np.nan)
    ret_next = ret_next.fillna(0.0)  # derniere barre : rendement futur inconnu -> 0 (pas de hold-out)
    funding = _pivot(panel, "funding").reindex(index=elig.index, columns=keep).fillna(0.0).astype(float)

    return Dataset(
        dates=pd.DatetimeIndex(elig.index),
        symbols=[str(s) for s in keep],
        features=features.astype(np.float32),
        closes=close.to_numpy(dtype=np.float64),
        ret_next=ret_next.to_numpy(dtype=np.float64),
        funding=funding.to_numpy(dtype=np.float64),
        elig=elig.to_numpy(dtype=bool),
    )


def oos_mask(n: int, proto: dict = PROTO) -> np.ndarray:
    """Masque OOS = union des fenetres test de purged_splits (indices)."""
    from socle.backtest.walkforward import purged_splits
    m = np.zeros(int(n), dtype=bool)
    for _ts, _te, ss, se in purged_splits(int(n), proto["train"], proto["test"], proto["embargo"]):
        m[ss:se] = True
    return m
