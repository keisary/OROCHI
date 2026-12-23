"""Features causales v2 (information <= t uniquement) — A4 deep.

Les features v0 (FEATURES) restent intactes ; FEATURES_V2 ajoute des features de
regime / qualite de tendance / crowding, toutes construites avec rolling/shift.
"""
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

# Features ajoutees en v2 (deep). Toute feature doit etre causale (<= t).
FEATURES_V2 = FEATURES + [
    "vol_5",
    "vol_ratio",
    "ret_30_rank",
    "mom_t",
    "dd_30",
    "range_20",
    "funding_30_z",
    "taker_7",
    "qv_growth",
    "btc_ret_30",
    "btc_vol_20",
    "btc_dd_30",
    "rel_mom",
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
    high: pd.DataFrame | None = None,
    low: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Calcule les features larges (index=ts, colonnes=symbol), 100% causales.

    Toute serie est construite avec pct_change / rolling / shift : la valeur a t
    ne depend que des barres <= t. Aucun high/low/close futur n'est utilise.
    """
    c = closes.sort_index().astype(float)
    ret1 = c.pct_change()
    vol5 = ret1.rolling(5, min_periods=5).std(ddof=1)
    vol20 = ret1.rolling(20, min_periods=20).std(ddof=1)
    vol_ratio = (vol5 / vol20.replace(0.0, np.nan)).clip(upper=10.0)
    ret5 = c / c.shift(5) - 1.0
    ret30 = c / c.shift(30) - 1.0
    ret_30_rank = ret30.rank(axis=1, pct=True)
    mom_t = ret30 / (vol20 * np.sqrt(30.0)).replace(0.0, np.nan)
    dd_30 = c / c.rolling(30, min_periods=20).max() - 1.0

    if high is not None and low is not None:
        h = high.reindex(index=c.index, columns=c.columns).astype(float)
        lo = low.reindex(index=c.index, columns=c.columns).astype(float)
        rng = (h - lo) / c.replace(0.0, np.nan)
        range_20 = rng.rolling(20, min_periods=20).mean()
    else:
        range_20 = pd.DataFrame(np.nan, index=c.index, columns=c.columns)

    # funding : moyenne 7j puis z cross-sectionnel du jour
    if funding is not None:
        f = funding.reindex(index=c.index, columns=c.columns).astype(float).fillna(0.0)
        f7 = f.rolling(7, min_periods=3).mean()
        funding_z = _cs_z(f7)
        f30 = f.rolling(30, min_periods=15).sum()
        funding_30_z = _cs_z(f30)
    else:
        funding_z = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        funding_30_z = pd.DataFrame(np.nan, index=c.index, columns=c.columns)

    qv = quote_volume.reindex(index=c.index, columns=c.columns).astype(float)
    tbq = taker_buy_quote.reindex(index=c.index, columns=c.columns).astype(float)
    taker_ratio = tbq / qv.replace(0.0, np.nan)
    taker_7 = taker_ratio.rolling(7, min_periods=7).mean()

    sma20 = c.rolling(20, min_periods=20).mean()
    dist_sma20 = c / sma20 - 1.0

    age = qv.notna().cumsum().astype(float)

    log_qv = np.log1p(qv.clip(lower=0.0))
    qv30 = log_qv.rolling(30, min_periods=30).mean()
    z_qvol30 = _cs_z(qv30)
    qv_growth = log_qv.rolling(7, min_periods=5).mean() - qv30

    disp = ret1.std(axis=1, ddof=0)
    dispersion = pd.DataFrame(np.broadcast_to(np.asarray(disp)[:, None], (len(c), c.shape[1])),
                              index=c.index, columns=c.columns)

    # beta BTC : cov/var glissants 60j (min 40 observations)
    if btc_symbol in ret1.columns:
        b = ret1[btc_symbol]
        r = ret1
        cov = (r.mul(b, axis=0)).rolling(60, min_periods=40).mean() \
            - r.rolling(60, min_periods=40).mean().mul(b.rolling(60, min_periods=40).mean(), axis=0)
        var_b = b.rolling(60, min_periods=40).var(ddof=0)
        beta = cov.div(var_b.replace(0.0, np.nan), axis=0)
        btc_ret30 = ret30[btc_symbol].reindex(c.index)
        btc_vol20 = vol20[btc_symbol].reindex(c.index)
        btc_dd30 = dd_30[btc_symbol].reindex(c.index)
        ones = pd.DataFrame(1.0, index=c.index, columns=c.columns)
        btc_ret_30 = ones.mul(btc_ret30, axis=0)
        btc_vol_20 = ones.mul(btc_vol20, axis=0)
        btc_dd_30 = ones.mul(btc_dd30, axis=0)
        rel_mom = ret30.sub(btc_ret30, axis=0)
    else:
        beta = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        btc_ret_30 = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        btc_vol_20 = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        btc_dd_30 = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
        rel_mom = pd.DataFrame(np.nan, index=c.index, columns=c.columns)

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
        # v2
        "vol_5": vol5,
        "vol_ratio": vol_ratio,
        "ret_30_rank": ret_30_rank,
        "mom_t": mom_t,
        "dd_30": dd_30,
        "range_20": range_20,
        "funding_30_z": funding_30_z,
        "taker_7": taker_7,
        "qv_growth": qv_growth,
        "btc_ret_30": btc_ret_30,
        "btc_vol_20": btc_vol_20,
        "btc_dd_30": btc_dd_30,
        "rel_mom": rel_mom,
    }


# features "par (date, symbole)" (les autres sont constantes par date)
_TS_FEATURES = None


def signal_frame(
    closes: pd.DataFrame,
    quote_volume: pd.DataFrame,
    taker_buy_quote: pd.DataFrame,
    funding: pd.DataFrame | None,
    elig: pd.DataFrame,
    lookback_signal: int = 30,
    btc_symbol: str = "BTCUSDT",
    high: pd.DataFrame | None = None,
    low: pd.DataFrame | None = None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Table longue des signaux tsmom_30 eligibles avec features causales.

    ``features`` : liste des features a inclure (defaut : FEATURES, v0).
    Colonnes : date_idx, ts, symbol, side, <features>, label (NaN).
    """
    feats = list(FEATURES if features is None else features)
    c = closes.sort_index().astype(float)
    dates = c.index
    day_idx = pd.Series(np.arange(len(dates)), index=dates)
    mats = feature_matrices(c, quote_volume, taker_buy_quote, funding,
                            btc_symbol=btc_symbol, high=high, low=low)
    mom = c / c.shift(lookback_signal) - 1.0
    side = np.sign(mom).fillna(0.0)

    frames = []
    elig_l = elig.reindex(index=c.index, columns=c.columns).fillna(False).astype(bool)
    mask = (elig_l & (side != 0.0)).stack()
    keep = mask[mask].index
    if len(keep) == 0:
        return pd.DataFrame(columns=["date_idx", "ts", "symbol", "side", *feats, "label"])
    df = pd.DataFrame(index=keep)
    df["date_idx"] = day_idx.reindex(keep.get_level_values(0)).to_numpy()
    df["ts"] = keep.get_level_values(0)
    df["symbol"] = keep.get_level_values(1)
    df["side"] = side.stack().reindex(keep).to_numpy()
    for name in feats:
        if name == "side":
            continue
        df[name] = mats[name].stack().reindex(keep).to_numpy()
    df["label"] = np.nan
    df = df.reset_index(drop=True)
    return df
