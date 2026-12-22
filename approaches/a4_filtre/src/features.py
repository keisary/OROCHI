"""Features causales au temps du signal (cloture t, information <= t uniquement)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "side",
    "vol_20",
    "ret_5",
    "ret_30",
    "funding_z",
    "taker_ratio",
    "dist_sma20",
    "age",
    "z_qvol30",
    "dispersion",
    "beta_btc",
]


def _cs_z(x: pd.DataFrame) -> pd.DataFrame:
    """Z-score cross-sectionnel ligne par ligne (ddof=0, std nulle -> NaN)."""
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0).replace(0.0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def feature_matrices(
    closes: pd.DataFrame,
    quote_volume: pd.DataFrame,
    taker_buy_quote: pd.DataFrame,
    funding: pd.DataFrame | None,
    btc_symbol: str = "BTCUSDT",
) -> dict[str, pd.DataFrame]:
    """Calcule les features larges (index=ts, colonnes=symbol), 100% causales.

    Toute serie est construite avec pct_change / rolling / shift : la valeur a t
    ne depend que des barres <= t. Aucun high/low/close futur n'est utilise.
    """
    c = closes.sort_index().astype(float)
    ret1 = c.pct_change()
    vol20 = ret1.rolling(20, min_periods=20).std(ddof=1)
    ret5 = c / c.shift(5) - 1.0
    ret30 = c / c.shift(30) - 1.0

    # funding : moyenne 7j puis z cross-sectionnel du jour
    if funding is not None:
        f = funding.reindex(index=c.index, columns=c.columns).astype(float).fillna(0.0)
        f7 = f.rolling(7, min_periods=3).mean()
        funding_z = _cs_z(f7)
    else:
        funding_z = pd.DataFrame(np.nan, index=c.index, columns=c.columns)

    qv = quote_volume.reindex(index=c.index, columns=c.columns).astype(float)
    tbq = taker_buy_quote.reindex(index=c.index, columns=c.columns).astype(float)
    taker_ratio = tbq / qv.replace(0.0, np.nan)

    sma20 = c.rolling(20, min_periods=20).mean()
    dist_sma20 = c / sma20 - 1.0

    age = qv.notna().cumsum().astype(float)

    log_qv = np.log1p(qv.clip(lower=0.0))
    qv30 = log_qv.rolling(30, min_periods=30).mean()
    z_qvol30 = _cs_z(qv30)

    dispersion = ret1.std(axis=1, ddof=0)

    # beta BTC : cov/var glissants 60j (min 40 observations)
    if btc_symbol in ret1.columns:
        b = ret1[btc_symbol]
        r = ret1
        cov = (r.mul(b, axis=0)).rolling(60, min_periods=40).mean() \
            - r.rolling(60, min_periods=40).mean().mul(b.rolling(60, min_periods=40).mean(), axis=0)
        var_b = b.rolling(60, min_periods=40).var(ddof=0)
        beta = cov.div(var_b.replace(0.0, np.nan), axis=0)
    else:
        beta = pd.DataFrame(np.nan, index=c.index, columns=c.columns)

    return {
        "vol_20": vol20,
        "ret_5": ret5,
        "ret_30": ret30,
        "funding_z": funding_z,
        "taker_ratio": taker_ratio,
        "dist_sma20": dist_sma20,
        "age": age,
        "z_qvol30": z_qvol30,
        "dispersion": dispersion,
        "beta_btc": beta,
    }


def signal_frame(
    closes: pd.DataFrame,
    quote_volume: pd.DataFrame,
    taker_buy_quote: pd.DataFrame,
    funding: pd.DataFrame | None,
    elig: pd.DataFrame,
    lookback_signal: int = 30,
    btc_symbol: str = "BTCUSDT",
) -> pd.DataFrame:
    """Table longue des signaux tsmom_30 eligibles avec features causales.

    Colonnes : date_idx, ts, symbol, side, label-side features (FEATURES), label (NaN).
    """
    c = closes.sort_index().astype(float)
    dates = c.index
    day_idx = pd.Series(np.arange(len(dates)), index=dates)
    mats = feature_matrices(c, quote_volume, taker_buy_quote, funding, btc_symbol=btc_symbol)
    mom = c / c.shift(lookback_signal) - 1.0
    side = np.sign(mom).fillna(0.0)

    frames = []
    elig_l = elig.reindex(index=c.index, columns=c.columns).fillna(False).astype(bool)
    # mask union : eligible et signal non nul
    mask = (elig_l & (side != 0.0)).stack()
    keep = mask[mask].index  # MultiIndex (ts, symbol)
    if len(keep) == 0:
        return pd.DataFrame(columns=["date_idx", "ts", "symbol", "side", *FEATURES, "label"])
    df = pd.DataFrame(index=keep)
    df["date_idx"] = day_idx.reindex(keep.get_level_values(0)).to_numpy()
    df["ts"] = keep.get_level_values(0)
    df["symbol"] = keep.get_level_values(1)
    df["side"] = side.stack().reindex(keep).to_numpy()
    for name in [
        "vol_20", "ret_5", "ret_30", "funding_z", "taker_ratio",
        "dist_sma20", "age", "z_qvol30", "beta_btc",
    ]:
        df[name] = mats[name].stack().reindex(keep).to_numpy()
    disp = mats["dispersion"].reindex(keep.get_level_values(0)).to_numpy()
    df["dispersion"] = disp
    df["label"] = np.nan
    df = df.reset_index(drop=True)
    return df


def assemble_features(**kwargs) -> pd.DataFrame:
    """Alias public de signal_frame (nom utilise par les tests)."""
    return signal_frame(**kwargs)
