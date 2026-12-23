"""Donnees A5 : panel tronque au 2026-05-31, univers top-50, matrice dense 30 actifs, regimes.

Toutes les fonctions sont pures (pas d'effet de bord) et causales :
un regime a la date t n'utilise que les rendements <= t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STORE_ROOT = "D:/OROCHI/data"
PANEL_END = pd.Timestamp("2026-05-31", tz="UTC")  # hold-out 2026-06-01 -> 2026-12-21 interdit
DENSE_START = pd.Timestamp("2020-11-01", tz="UTC")
N_ASSETS = 30
WINDOW = 20
PROTO = {"train": 365, "test": 90, "embargo": 7}


def load_panel(store_root: str = STORE_ROOT, end: pd.Timestamp = PANEL_END) -> pd.DataFrame:
    """Panel crypto_1d + funding, tronque a ``end`` (defaut 2026-05-31 UTC)."""
    from socle.data.store import PanelStore

    st = PanelStore(store_root)
    bars = st.read_panel("crypto_1d")
    try:
        fund = st.read_panel("funding_1d")
    except FileNotFoundError:  # pragma: no cover - data always present
        fund = None
    bars = bars.copy()
    bars["ts"] = pd.to_datetime(bars["ts"], utc=True)
    if fund is not None and not fund.empty:
        fund = fund.rename(columns={"funding_rate": "funding"}).copy()
        fund["ts"] = pd.to_datetime(fund["ts"], utc=True)
        bars = bars.merge(fund[["ts", "symbol", "funding"]], on=["ts", "symbol"], how="left")
    bars = bars[bars["ts"] <= end]
    return bars.sort_values(["ts", "symbol"]).reset_index(drop=True)


def pivot(panel: pd.DataFrame, col: str, agg: str = "last") -> pd.DataFrame:
    """Panel long -> large (index ts, colonnes symbol)."""
    return (panel.pivot_table(index="ts", columns="symbol", values=col, aggfunc=agg)
            .sort_index().astype(float))


def eligibility(panel: pd.DataFrame, top: int = 50, min_history: int = 30,
                lookback: int = 30) -> pd.DataFrame:
    """Regle COMMON (identique a tools/run_baselines.py) : top-50 par volume quote
    median rolling 30 j, historique >= 30 j. Causale (aucune donnee future)."""
    qv = pivot(panel, "quote_volume")
    med = qv.rolling(lookback, min_periods=lookback).median()
    rank = med.rank(axis=1, ascending=False, method="min")
    hist = qv.notna().cumsum()
    ok = (rank <= top) & (hist >= min_history)
    return ok.fillna(False)


def returns_wide(closes: pd.DataFrame) -> pd.DataFrame:
    """Rendements simples journaliers (t-1 -> t), NaN sur la premiere barre."""
    return closes / closes.shift(1) - 1.0


def dense_assets(panel: pd.DataFrame, start: pd.Timestamp = DENSE_START,
                 n_assets: int = N_ASSETS) -> list[str]:
    """Top-N actifs par volume quote median parmi ceux couverts sans trou depuis ``start``."""
    closes = pivot(panel, "close")
    tail = closes.loc[closes.index >= start]
    dense_cols = [c for c in tail.columns if tail[c].notna().all()]
    qv = pivot(panel, "quote_volume")
    med = qv.loc[qv.index >= start, dense_cols].median().sort_values(ascending=False)
    return list(med.head(n_assets).index)


def dense_matrix(panel: pd.DataFrame, start: pd.Timestamp = DENSE_START,
                 n_assets: int = N_ASSETS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matrice dense rendements (dates x n_assets) + funding (dates x n_assets).

    Les actifs sont choisis sur le volume (aucun rendement futur utilise) et sont
    complets du debut a la fin de la fenetre de developpement.
    """
    syms = dense_assets(panel, start=start, n_assets=n_assets)
    closes = pivot(panel, "close")
    rets = returns_wide(closes)
    sub = rets.loc[rets.index >= start, syms]
    # premiere ligne : le rendement depend de la cloture precedente, disponible ou non
    sub = sub.iloc[1:]
    assert not sub.isna().any().any(), "matrice dense attendue sans NaN"
    fund = pivot(panel, "funding")
    fsub = fund.reindex(index=sub.index, columns=syms)
    return sub, fsub


def regime_series(rets_dense: pd.DataFrame) -> pd.DataFrame:
    """Label de regime causal : vol haute/basse x tendance.

    - mkt_t = rendement moyen cross-sectionnel a t ;
    - vol20_t = std rolling 20 j de mkt (donnees <= t) ; vol_med_t = mediane rolling 365 j ;
    - vol_hi_t = vol20_t > vol_med_t ;
    - trend_up_t = somme rolling 20 j de mkt > 0 ;
    - regime = 2*vol_hi + (1 - trend_up) in {0,1,2,3}.
    Regime = -1 pendant le warmup (vol_med non definie).
    """
    mkt = rets_dense.mean(axis=1)
    vol20 = mkt.rolling(20, min_periods=20).std()
    vol_med = vol20.rolling(365, min_periods=120).median()
    vol_hi = vol20 > vol_med
    trend_up = mkt.rolling(20, min_periods=20).sum() > 0
    regime = (vol_hi.astype(int) * 2 + (~trend_up).astype(int)).astype(int)
    regime = regime.where(vol_med.notna() & vol20.notna(), -1)
    return pd.DataFrame({"mkt": mkt, "vol20": vol20, "vol_med": vol_med,
                         "vol_hi": vol_hi, "trend_up": trend_up, "regime": regime})


def build_windows(rets: pd.DataFrame, regimes: pd.DataFrame, window: int = WINDOW,
                  end=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fenetres glissantes (N, window, A) + regime conditionnel (regime a i-1).

    Retourne (X, y_regime, dates_de_fin). Une fenetre demarrant a i est etiquetee par
    le regime observe a i-1 (information disponible au debut de la fenetre).
    """
    r = rets.to_numpy(dtype=np.float64)
    reg = regimes["regime"].to_numpy(dtype=int)
    dates = rets.index
    rows, labels, starts = [], [], []
    last_start = len(r) - window
    for i in range(1, last_start + 1):
        if end is not None and dates[i + window - 1] > end:
            break
        if reg[i - 1] < 0:
            continue
        rows.append(r[i:i + window])
        labels.append(int(reg[i - 1]))
        starts.append(i)
    if not rows:
        return (np.zeros((0, window, r.shape[1])), np.zeros(0, dtype=int), np.zeros(0, dtype=int))
    return np.stack(rows), np.asarray(labels, dtype=int), np.asarray(starts, dtype=int)


def regime_transition(labels: np.ndarray, n_regimes: int = 4) -> np.ndarray:
    """Matrice de transition empirique des regimes (lissage +1)."""
    counts = np.ones((n_regimes, n_regimes), dtype=float)
    for a, b in zip(labels[:-1], labels[1:]):
        counts[int(a), int(b)] += 1.0
    return counts / counts.sum(axis=1, keepdims=True)
