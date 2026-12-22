"""Features causales A3 — Le Trend (Deep Momentum Network).

Toutes les features sont calculees uniquement avec l'information <= t :
- z-scores transversaux par date (meme date, autres symboles : disponible a la cloture t) ;
- z-scores temporels glissants (fenetres passees se terminant a t) ;
- aucune statistique globale sur l'echantillon.

Features (5) par (date, symbole) :
  0. ret1_z   : rendement 1 j (borne +-50 %) standardise transversalement par date
  1. vol20_z  : log(vol 20 j des rendements) standardise transversalement par date
  2. vol_z    : z-score temporel 30 j de log1p(quote_volume)
  3. fund_z   : z-score temporel 30 j du funding journalier
  4. taker_z  : z-score temporel 20 j du ratio taker_buy_base / volume
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURE_NAMES = ["ret1_z", "vol20_z", "vol_z", "fund_z", "taker_z"]
SEQ_LEN = 60
MIN_VALID_IN_SEQ = 45
TOP = 50
MIN_HISTORY = 30
VOL_LOOKBACK = 30

# Hold-out final (2026-06-01 -> 2026-12-21) : jamais utilise en developpement.
DEV_END = pd.Timestamp("2026-05-31", tz="UTC")


def load_dev_panel(store_root: str = "D:/OROCHI/data"):
    """Charge le panel crypto_1d + funding_1d, tronque au 2026-05-31 inclus (hold-out exclu).

    Retourne le panel long avec la colonne ``funding`` (comme tools/run_baselines.py).
    """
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
    ts = pd.to_datetime(bars["ts"], utc=True)
    bars = bars.loc[ts <= DEV_END].reset_index(drop=True)
    return bars


@dataclass
class Features:
    dates: pd.DatetimeIndex
    symbols: list[str]
    X: np.ndarray        # (T, S, F) float32 — features causales
    fwd: np.ndarray      # (T, S) float32 — rendement t -> t+1 (label)
    fund: np.ndarray     # (T, S) float32 — funding journalier (cout)
    closes: np.ndarray   # (T, S) float64 — cloture (pour le backtest juge)
    elig: np.ndarray     # (T, S) bool — univers juge top-50 volume median 30 j
    ready: np.ndarray    # (T, S) bool — sequence de 60 j exploitable

    @property
    def T(self) -> int:
        return int(self.X.shape[0])

    @property
    def S(self) -> int:
        return int(self.X.shape[1])


def _pivot(panel: pd.DataFrame, col: str, aggfunc: str = "last") -> pd.DataFrame:
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc=aggfunc)
            .sort_index().astype(float))


def eligibility(panel: pd.DataFrame, top: int = TOP, min_history: int = MIN_HISTORY,
                lookback: int = VOL_LOOKBACK) -> pd.DataFrame:
    """Univers juge : top-N par volume quote median 30 j, historique >= min_history jours.

    Regle identique a ``tools/run_baselines.py::eligibility``.
    """
    qv = _pivot(panel, "quote_volume")
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False)


def _cs_z(x: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Z-score transversal par date (meme-date uniquement — causal)."""
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0).replace(0.0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0).clip(-clip, clip)


def _ts_z(x: pd.DataFrame, window: int, min_periods: int, clip: float = 3.0) -> pd.DataFrame:
    """Z-score temporel glissant causal (fenetre terminee a t)."""
    mu = x.rolling(window, min_periods=min_periods).mean()
    sd = x.rolling(window, min_periods=min_periods).std(ddof=0).replace(0.0, np.nan)
    return ((x - mu) / sd).clip(-clip, clip)


def feature_frames(panel: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Calcule les 5 features causales en large (index=ts, colonnes=symbol)."""
    closes = _pivot(panel, "close")
    qv = _pivot(panel, "quote_volume")
    volume = _pivot(panel, "volume")
    taker = _pivot(panel, "taker_buy_base")
    if "funding" in panel.columns:
        fund = _pivot(panel, "funding", aggfunc="sum").fillna(0.0)
    else:
        fund = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)

    rets = closes.pct_change(fill_method=None)
    ret_feat = rets.clip(-0.5, 0.5)
    vol20 = rets.rolling(20, min_periods=10).std(ddof=0)
    logvol = np.log1p(qv.clip(lower=0.0))
    ratio = (taker / volume).where(volume > 0).clip(0.0, 1.0)

    f1 = _cs_z(ret_feat)
    f2 = _cs_z(np.log(vol20.clip(lower=1e-4)))
    f3 = _ts_z(logvol, window=30, min_periods=15)
    f4 = _ts_z(fund, window=30, min_periods=15)
    f5 = _ts_z(ratio, window=20, min_periods=10)
    return f1, f2, f3, f4, f5


def build_features(panel: pd.DataFrame, seq_len: int = SEQ_LEN,
                   min_valid: int = MIN_VALID_IN_SEQ) -> Features:
    """Construit les tenseurs A3 a partir du panel long (deja filtre sans la barre en cours)."""
    panel = panel.copy()
    panel["ts"] = pd.to_datetime(panel["ts"], utc=True)
    closes = _pivot(panel, "close")
    qv = _pivot(panel, "quote_volume")
    elig = eligibility(panel)
    frames = feature_frames(panel)

    dates = pd.DatetimeIndex(closes.index)
    symbols = list(closes.columns)
    X = np.stack([f.reindex(index=dates, columns=symbols).fillna(0.0).to_numpy(np.float32)
                  for f in frames], axis=-1).astype(np.float32)

    fwd = closes.pct_change(fill_method=None).shift(-1)
    fwd = fwd.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 5.0)

    if "funding" in panel.columns:
        fund = _pivot(panel, "funding", aggfunc="sum").reindex(index=dates, columns=symbols).fillna(0.0)
    else:
        fund = pd.DataFrame(0.0, index=dates, columns=symbols)

    valid = (closes.notna() & qv.notna()).astype(float)
    n_valid = valid.rolling(seq_len, min_periods=1).sum()
    t_idx = np.arange(len(dates))
    ready = (n_valid.to_numpy() >= float(min_valid)) & (t_idx >= seq_len - 1)[:, None]

    return Features(
        dates=dates,
        symbols=symbols,
        X=X,
        fwd=fwd.to_numpy(np.float32),
        fund=fund.to_numpy(np.float32),
        closes=closes.to_numpy(np.float64),
        elig=elig.reindex(index=dates, columns=symbols).fillna(False).to_numpy(bool),
        ready=ready,
    )


def build_sequences(X: np.ndarray, elig: np.ndarray, ready: np.ndarray,
                    t0: int, t1: int, seq_len: int = SEQ_LEN) -> dict:
    """Empile les sequences (M, seq_len, F) des couples (date, symbole) actifs dans [t0, t1).

    Retourne x (M, L, F) float32, t_idx (M) et s_idx (M) locaux a la fenetre [t0, t1).
    Une date sans couple actif est simplement absente (poids nul de fait).
    """
    x_parts, t_parts, s_parts = [], [], []
    for t in range(max(int(t0), seq_len - 1), int(t1)):
        syms = np.flatnonzero(elig[t] & ready[t])
        if syms.size == 0:
            continue
        seq = X[t - seq_len + 1:t + 1][:, syms, :].transpose(1, 0, 2).astype(np.float32)
        x_parts.append(seq)
        t_parts.append(np.full(syms.size, t - t0, dtype=np.int64))
        s_parts.append(syms.astype(np.int64))
    if not x_parts:
        return {"x": np.zeros((0, seq_len, X.shape[-1]), dtype=np.float32),
                "t_idx": np.zeros(0, dtype=np.int64), "s_idx": np.zeros(0, dtype=np.int64),
                "T": int(t1 - t0), "S": int(X.shape[1])}
    return {
        "x": np.concatenate(x_parts, axis=0),
        "t_idx": np.concatenate(t_parts),
        "s_idx": np.concatenate(s_parts),
        "T": int(t1 - t0),
        "S": int(X.shape[1]),
    }
