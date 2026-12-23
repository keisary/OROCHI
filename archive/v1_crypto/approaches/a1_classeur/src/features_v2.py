"""Features v2 (enrichies, causales) pour A1 « Le Classeur » — deep-dive.

Toutes les matrices sont en large (index = ts, colonnes = symbol) et n'utilisent
QUE des donnees <= t. Deux blocs :

  - ``build_features_v2(panel)`` : features brutes (momentum, risque, volume,
    funding, age, regime de marche) ;
  - ``cs_rank(features, eligible)`` : rang percentile cross-sectionnel par date
    parmi les noms eligibles (0..1), qui est la representation de reference.

``FEATURE_GROUPS`` permet les ablations par groupe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import pivot

BT_SYMBOL = "BTCUSDT"

GROUPS: dict[str, list[str]] = {
    "momentum": ["ret_1", "ret_3", "ret_7", "ret_14", "ret_21", "ret_30", "ret_60",
                 "ret_90", "mom_vol_7", "mom_vol_30", "ret_7_minus_1"],
    "risk": ["vol_7", "vol_30", "vol_60", "vol_ratio", "range", "skew_30", "maxret_30",
             "dd_30", "high_180", "idio_vol_30", "beta_btc"],
    "volume": ["log_qv", "qv_z30", "taker_buy_ratio", "taker_buy_ratio_7", "log_trades",
               "trade_size", "amihud"],
    "funding": ["fund_mean_7", "fund_mean_30", "fund_z_7", "fund_prev", "fund_std_30"],
    "age": ["age"],
}
REGIME = ["btc_ret_30", "btc_vol_30", "cs_disp", "cs_fund_mean"]
ALL_BASE = [n for g in GROUPS.values() for n in g] + REGIME
CS_EXCLUDED = set(REGIME)          # constantes par date -> pas de rang cross-sectionnel


def build_features_v2(panel: pd.DataFrame, btc_symbol: str = BT_SYMBOL) -> dict[str, pd.DataFrame]:
    """Features brutes v2 (dict nom -> DataFrame ts x symbol), causales (<= t)."""
    close = pivot(panel, "close")
    high = pivot(panel, "high")
    low = pivot(panel, "low")
    vol = pivot(panel, "volume")
    qv = pivot(panel, "quote_volume")
    trades = pivot(panel, "trades")
    tbb = pivot(panel, "taker_buy_base")
    idx, cols = close.index, close.columns
    ret1 = close.pct_change()
    if btc_symbol in ret1.columns:
        btc1 = ret1[btc_symbol]
    else:
        btc1 = ret1.iloc[:, 0]

    f: dict[str, pd.DataFrame] = {}

    def put(name: str, df: pd.DataFrame) -> None:
        f[name] = df.reindex(index=idx, columns=cols).astype(float)

    # ---- momentum (fenetres 1..90 j) --------------------------------------
    for k in (1, 3, 7, 14, 21, 30, 60, 90):
        put(f"ret_{k}", close.pct_change(k))
    ret_7, ret_30 = f["ret_7"], f["ret_30"]

    # ---- risque / volatilite ----------------------------------------------
    vol_7 = ret1.rolling(7, min_periods=7).std()
    vol_30 = ret1.rolling(30, min_periods=30).std()
    vol_60 = ret1.rolling(60, min_periods=60).std()
    put("vol_7", vol_7)
    put("vol_30", vol_30)
    put("vol_60", vol_60)
    put("vol_ratio", vol_7 / vol_30.replace(0.0, np.nan))
    put("range", (high - low) / close.replace(0.0, np.nan))
    put("skew_30", ret1.rolling(30, min_periods=30).skew())
    put("maxret_30", ret1.rolling(30, min_periods=30).max())
    hi30 = close.rolling(30, min_periods=30).max()
    hi180 = close.rolling(180, min_periods=120).max()
    put("dd_30", close / hi30.replace(0.0, np.nan) - 1.0)
    put("high_180", close / hi180.replace(0.0, np.nan) - 1.0)

    # ---- beta / residuel vs BTC -------------------------------------------
    cov = ret1.rolling(30, min_periods=20).cov(btc1)
    var = btc1.rolling(30, min_periods=20).var().replace(0.0, np.nan)
    beta = (cov.div(var, axis=0)).clip(-3.0, 5.0)
    put("beta_btc", beta)
    btc_ret_30 = btc1.rolling(30, min_periods=20).sum()
    put("mom_vol_7", ret_7 / (vol_30.replace(0.0, np.nan) * np.sqrt(7.0)))
    put("mom_vol_30", ret_30 / (vol_30.replace(0.0, np.nan) * np.sqrt(30.0)))
    put("ret_7_minus_1", ret_7 - f["ret_1"])
    resid = ret1.sub(beta.mul(btc1, axis=0))
    put("idio_vol_30", resid.rolling(30, min_periods=20).std())

    # ---- volume / liquidite ------------------------------------------------
    put("log_qv", np.log1p(qv.clip(lower=0.0)))
    qv_mu = qv.rolling(30, min_periods=30).mean()
    qv_sd = qv.rolling(30, min_periods=30).std().replace(0.0, np.nan)
    put("qv_z30", (qv - qv_mu) / qv_sd)
    tbr = tbb / vol.replace(0.0, np.nan)
    put("taker_buy_ratio", tbr)
    put("taker_buy_ratio_7", tbr.rolling(7, min_periods=7).mean())
    put("log_trades", np.log1p(trades.clip(lower=0.0)))
    put("trade_size", np.log1p(qv.clip(lower=0.0) / trades.clip(lower=1.0).replace(0.0, np.nan)))
    amihud = (ret1.abs() / qv.replace(0.0, np.nan)).rolling(30, min_periods=30).mean()
    put("amihud", np.log1p(amihud * 1e9))

    # ---- funding -----------------------------------------------------------
    if "funding" in panel.columns:
        fund = pivot(panel, "funding", agg="sum").reindex(index=idx, columns=cols)
        fm7 = fund.rolling(7, min_periods=7).mean()
        fm30 = fund.rolling(30, min_periods=30).mean()
        fs7 = fund.rolling(7, min_periods=7).std().replace(0.0, np.nan)
        put("fund_mean_7", fm7)
        put("fund_mean_30", fm30)
        put("fund_z_7", (fund - fm7) / fs7)
        put("fund_prev", fund.shift(1))
        put("fund_std_30", fund.rolling(30, min_periods=30).std())
    else:
        for name in GROUPS["funding"]:
            put(name, pd.DataFrame(np.nan, index=idx, columns=cols))

    # ---- age ---------------------------------------------------------------
    put("age", close.notna().cumsum().astype(float))

    # ---- regime (meme valeur pour tous les noms a une date) ---------------
    put("btc_ret_30", pd.DataFrame(np.repeat(btc_ret_30.to_numpy()[:, None], len(cols), axis=1),
                                   index=idx, columns=cols))
    btc_vol_30 = btc1.rolling(30, min_periods=20).std()
    put("btc_vol_30", pd.DataFrame(np.repeat(btc_vol_30.to_numpy()[:, None], len(cols), axis=1),
                                   index=idx, columns=cols))
    return f


def add_regime_features(features: dict[str, pd.DataFrame], eligible: pd.DataFrame) -> None:
    """Ajoute cs_disp (dispersion des ret_1 eligibles) et cs_fund_mean (funding moyen).

    Modifie ``features`` en place ; purement cross-sectionnel donc causal.
    """
    first = features["ret_1"]
    idx, cols = first.index, first.columns
    if "cs_disp" not in features:
        r1 = features["ret_1"].where(eligible.reindex(index=idx, columns=cols).fillna(False))
        disp = r1.std(axis=1)
        features["cs_disp"] = pd.DataFrame(np.repeat(disp.to_numpy()[:, None], len(cols), axis=1),
                                           index=idx, columns=cols)
    if "cs_fund_mean" not in features and "fund_mean_7" in features:
        fm = features["fund_mean_7"].where(eligible.reindex(index=idx, columns=cols).fillna(False))
        m = fm.mean(axis=1)
        features["cs_fund_mean"] = pd.DataFrame(np.repeat(m.to_numpy()[:, None], len(cols), axis=1),
                                                index=idx, columns=cols)


def cs_rank(features: dict[str, pd.DataFrame], eligible: pd.DataFrame,
            exclude: set[str] | None = None) -> dict[str, pd.DataFrame]:
    """Rang percentile cross-sectionnel par date parmi les eligibles (0..1).

    Retourne un dict ``cs_<nom>`` -> DataFrame large ; NaN si non eligible.
    """
    excl = CS_EXCLUDED if exclude is None else set(exclude)
    out: dict[str, pd.DataFrame] = {}
    for name, df in features.items():
        if name in excl:
            continue
        m = eligible.reindex(index=df.index, columns=df.columns).fillna(False)
        out[f"cs_{name}"] = df.where(m).rank(axis=1, pct=True, ascending=True)
    return out


def build_feature_set(panel: pd.DataFrame, eligible: pd.DataFrame,
                      which: tuple[str, ...] = ("raw", "cs"),
                      drop_groups: tuple[str, ...] = ()) -> dict[str, pd.DataFrame]:
    """Assemble le jeu de features v2 (brutes + rangs cross-sectionnels).

    ``drop_groups`` retire des groupes de ``GROUPS`` (ablations) ; ``cs`` garde les
    rangs des features restantes ; le regime (constante par date) reste brut.
    """
    base = build_features_v2(panel)
    add_regime_features(base, eligible)
    dropped = set()
    for g in drop_groups:
        dropped.update(GROUPS.get(g, []))
    base = {k: v for k, v in base.items() if k not in dropped}
    # le regime n'est jamais transforme en rang
    out: dict[str, pd.DataFrame] = {}
    if "raw" in which:
        out.update(base)
    if "cs" in which:
        cs = cs_rank(base, eligible, exclude=CS_EXCLUDED)
        out.update(cs)
    return out


def cumulative_future_funding(panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Somme du funding des lignes t..t+h-1 (paye par un long tenu h jours).

    Convention du moteur : la ligne ts=t facture ``w_t * funding_t`` pour le
    rendement t -> t+1. Le label net est donc ``fwd_ret_h - somme(funding_t..t+h-1)``.
    (Quantite tournee vers le futur : label uniquement, jamais une feature.)
    """
    if "funding" not in panel.columns:
        return None
    fund = pivot(panel, "funding", agg="sum")
    acc = sum(fund.shift(-k) for k in range(int(h)))
    return acc
