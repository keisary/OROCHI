"""Features causales FX (1h / 4h) — familles, fenêtres et formules (M2).

Toutes les fenêtres se terminent à t (inclusive) : aucune feature n'utilise de donnée > t.
Sortie : DataFrame long (ts, symbol) + ~95 colonnes float32.

Familles :
  1. momentum / tendance        2. volatilité / range
  3. microstructure              4. temps / session
  5. cross-section & devises     6. multi-échelle 1h -> 4h (4h uniquement)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CURRENCIES = ("USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD", "SGD")
METALS = ("XAUUSD", "XAGUSD")
LN2 = np.log(2.0)

CFG: dict[str, dict] = {
    "1h": dict(
        ret_ks=(1, 2, 4, 8, 12, 24, 48, 72, 168, 336, 720),
        mom_ks=(4, 24, 168),
        ma_ws=(24, 96, 168, 720),
        boll_ws=(24, 96, 168),
        vol_ws=(12, 24, 48, 96, 168),
        sigma_w=96,
        atr_w=24,
        pk_ws=(24, 168),
        range_ws=(24, 168),
        mom_w=96,
        vov_w=720,
        volz_w=6240,
        vol_ratio=(24, 168),
        spread_med_w=24,
        spread_z_w=168,
        tv_w=168,
        rsi_w=14,
        ma_slope_div=4,
        cs_ks=(4, 24, 168),
        strength_ks=(24, 168),
        beta_w=168,
        corr_w=168,
    ),
    "4h": dict(
        ret_ks=(1, 2, 3, 6, 12, 18, 42, 84, 180),
        mom_ks=(1, 6, 42),
        ma_ws=(6, 24, 42, 180),
        boll_ws=(6, 24, 42),
        vol_ws=(3, 6, 12, 24, 42),
        sigma_w=24,
        atr_w=6,
        pk_ws=(6, 42),
        range_ws=(6, 42),
        mom_w=24,
        vov_w=180,
        volz_w=1560,
        vol_ratio=(6, 42),
        spread_med_w=6,
        spread_z_w=42,
        tv_w=42,
        rsi_w=14,
        ma_slope_div=4,
        cs_ks=(1, 6, 42),
        strength_ks=(6, 42),
        beta_w=42,
        corr_w=42,
    ),
}


# --------------------------------------------------------------------------- #
#  Familles 1-3 : par instrument (série propre de l'instrument)
# --------------------------------------------------------------------------- #
def _per_symbol(g: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    g = g.sort_values("ts").reset_index(drop=True)
    o = g["open"].astype(float).to_numpy()
    h = g["high"].astype(float).to_numpy()
    lo = g["low"].astype(float).to_numpy()
    c = g["close"].astype(float).to_numpy()
    v = g["volume"].astype(float).to_numpy()
    o, h, lo, c, v = (pd.Series(x) for x in (o, h, lo, c, v))

    out: dict[str, pd.Series] = {}
    ret1 = c.pct_change(fill_method=None)

    # --- 1. momentum / tendance
    for k in cfg["ret_ks"]:
        out[f"ret_{k}"] = c.pct_change(k, fill_method=None)
    sigma = ret1.rolling(cfg["sigma_w"], min_periods=cfg["sigma_w"]).std()
    for k in cfg["mom_ks"]:
        out[f"mom_sharpe_{k}"] = out[f"ret_{k}"] / (sigma * np.sqrt(k))
    for W in cfg["ma_ws"]:
        sma = c.rolling(W, min_periods=W).mean()
        out[f"ma_gap_{W}"] = np.log(c / sma)
        out[f"ma_slope_{W}"] = sma / sma.shift(W // cfg["ma_slope_div"]) - 1.0
    for W in cfg["boll_ws"]:
        mu = c.rolling(W, min_periods=W).mean()
        sd = c.rolling(W, min_periods=W).std()
        out[f"boll_z_{W}"] = (c - mu) / sd
        mn = c.rolling(W, min_periods=W).min()
        mx = c.rolling(W, min_periods=W).max()
        out[f"bb_pos_{W}"] = (c - mn) / (mx - mn)
        out[f"dd_{W}"] = c / mx - 1.0
    d = c.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    ag = up.ewm(alpha=1.0 / cfg["rsi_w"], adjust=False, min_periods=cfg["rsi_w"]).mean()
    al = dn.ewm(alpha=1.0 / cfg["rsi_w"], adjust=False, min_periods=cfg["rsi_w"]).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = ag / al
    out["rsi_14"] = 100.0 - 100.0 / (1.0 + rs)  # al == 0 -> rs = inf -> RSI = 100

    # --- 2. volatilité / range
    for W in cfg["vol_ws"]:
        out[f"vol_{W}"] = ret1.rolling(W, min_periods=W).std()
    a, b = cfg["vol_ratio"]
    out["vol_ratio"] = out[f"vol_{a}"] / out[f"vol_{b}"]
    pc = c.shift(1)
    tr = pd.concat([h - lo, (h - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    out["atr_norm"] = tr.rolling(cfg["atr_w"], min_periods=cfg["atr_w"]).mean() / c
    hl = np.log(h / lo) ** 2
    oc = np.log(c / o) ** 2
    for W in cfg["pk_ws"]:
        out[f"parkinson_{W}"] = np.sqrt(hl.rolling(W, min_periods=W).mean() / (4.0 * LN2))
        gk = 0.5 * hl - (2.0 * LN2 - 1.0) * oc
        out[f"gk_{W}"] = np.sqrt(gk.rolling(W, min_periods=W).mean().clip(lower=0.0))
    out["skew_W"] = ret1.rolling(cfg["mom_w"], min_periods=cfg["mom_w"]).skew()
    out["kurt_W"] = ret1.rolling(cfg["mom_w"], min_periods=cfg["mom_w"]).kurt()
    out["tail_max_W"] = ret1.abs().rolling(cfg["mom_w"], min_periods=cfg["mom_w"]).max()
    for W in cfg["range_ws"]:
        out[f"range_{W}"] = (h.rolling(W, min_periods=W).max() - lo.rolling(W, min_periods=W).min()) / c
    out["bar_range"] = (h - lo) / c
    out["gap"] = o / c.shift(1) - 1.0
    v_short = out[f"vol_{a}"]
    out["vol_of_vol"] = v_short.rolling(cfg["vov_w"], min_periods=cfg["vov_w"]).std()
    vz_m = v_short.rolling(cfg["volz_w"], min_periods=cfg["volz_w"] // 4).mean()
    vz_s = v_short.rolling(cfg["volz_w"], min_periods=cfg["volz_w"] // 4).std()
    out["vol_z_1y"] = (v_short - vz_m) / vz_s

    # --- 3. microstructure
    sp = g["spread_bps"].astype(float).reset_index(drop=True)
    out["spread_bps"] = sp
    out[f"spread_med_{cfg['spread_med_w']}"] = sp.rolling(cfg["spread_med_w"], min_periods=cfg["spread_med_w"]).median()
    out[f"spread_z_{cfg['spread_z_w']}"] = (
        sp - sp.rolling(cfg["spread_z_w"], min_periods=cfg["spread_z_w"]).mean()
    ) / sp.rolling(cfg["spread_z_w"], min_periods=cfg["spread_z_w"]).std()
    lv = np.log1p(v)
    out["ticks"] = lv
    out["tickvol_z"] = (lv - lv.rolling(cfg["tv_w"], min_periods=cfg["tv_w"]).mean()) / lv.rolling(
        cfg["tv_w"], min_periods=cfg["tv_w"]
    ).std()
    out["tickvol_rel"] = v / v.rolling(cfg["tv_w"], min_periods=cfg["tv_w"]).mean()
    vv = v.replace(0.0, np.nan)
    out["amihud"] = ret1.abs() / vv
    out["kyle"] = (h - lo) / np.sqrt(vv)
    out["spread_vol_corr"] = sp.rolling(cfg["tv_w"], min_periods=cfg["tv_w"]).corr(ret1.abs())

    res = pd.DataFrame(out)
    res.insert(0, "symbol", g["symbol"].iloc[0])
    res.insert(0, "ts", g["ts"].to_numpy())
    return res


# --------------------------------------------------------------------------- #
#  Famille 4 : temps / session (dépend seulement de l'horodatage)
# --------------------------------------------------------------------------- #
def _time_features(ts: pd.Series) -> pd.DataFrame:
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(ts).to_numpy(), utc=True))
    hour = t.hour.to_numpy()
    dow = t.day_of_week.to_numpy()
    out = pd.DataFrame({"ts": t.to_numpy()})
    out["hod_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hod_cos"] = np.cos(2 * np.pi * hour / 24.0)
    for i in range(4):  # lundi..jeudi ; vendredi = référence
        out[f"dow_{i + 1}"] = (dow == i).astype(float)
    out["sess_asia"] = ((hour >= 22) | (hour < 7)).astype(float)
    out["sess_london"] = ((hour >= 7) & (hour < 16)).astype(float)
    out["sess_ny"] = ((hour >= 12) & (hour < 22)).astype(float)
    out["sess_overlap"] = ((hour >= 12) & (hour < 16)).astype(float)
    hwo = ((dow + 1) % 7) * 24 + hour - 21.0  # 0 = dimanche 21:00 UTC
    out["hours_from_week_open"] = hwo.astype(float)
    out["hours_to_week_close"] = (120.0 - hwo).astype(float)
    out["is_last_bar_week"] = ((dow == 4) & (hour >= 20)).astype(float)
    out["is_first_bar_week"] = ((dow == 6) & (hour >= 21)).astype(float)
    out["is_rollover"] = (hour == 21).astype(float)
    per = pd.Series(t).dt.tz_localize(None).dt.to_period("M")
    last_of_month = pd.Series(t).groupby(per).transform("max")
    out["month_end_flag"] = (pd.Series(t).to_numpy() == last_of_month.to_numpy()).astype(float)
    return out


# --------------------------------------------------------------------------- #
#  Famille 5 : cross-section & force des devises
# --------------------------------------------------------------------------- #
def _cross_section(long: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    idx = long.set_index(["ts", "symbol"])
    out = pd.DataFrame(index=idx.index)
    ts_index = idx.index.get_level_values(0).unique()

    def wide(col: str) -> pd.DataFrame:
        return idx[col].unstack("symbol").reindex(ts_index)

    def flat(series_by_symbol: pd.DataFrame, name: str) -> None:
        s = series_by_symbol.stack().reindex(idx.index)
        out[name] = s.to_numpy()

    for k in cfg["cs_ks"]:
        w = wide(f"ret_{k}")
        cs_mean = w.mean(axis=1)
        cs_std = w.std(axis=1)
        flat(w.rank(axis=1, pct=True), f"cs_rank_ret_{k}")
        flat(w.sub(cs_mean, axis=0).div(cs_std.replace(0, np.nan), axis=0), f"cs_z_ret_{k}")
        out[f"cs_dispersion_{k}"] = w.std(axis=1).reindex(idx.index.get_level_values(0)).to_numpy()

    # forces de devises (paires FX uniquement)
    fx_cols = [s for s in idx.index.get_level_values(1).unique() if s not in METALS and len(s) == 6]
    for k in cfg["strength_ks"]:
        w = wide(f"ret_{k}")
        wfx = w[fx_cols]
        strength = {}
        for ccy in CURRENCIES:
            base_c = [s for s in fx_cols if s[:3] == ccy]
            quote_c = [s for s in fx_cols if s[3:] == ccy]
            frames = []
            if base_c:
                frames.append(wfx[base_c])
            if quote_c:
                frames.append(-wfx[quote_c])
            strength[ccy] = pd.concat(frames, axis=1).mean(axis=1) if frames else pd.Series(np.nan, index=wfx.index)
        S = pd.DataFrame(strength)  # ts x 8
        out[f"usd_strength_{k}"] = S["USD"].reindex(idx.index.get_level_values(0)).to_numpy()

        base = pd.Series([s[:3] for s in idx.index.get_level_values(1)], index=idx.index)
        quote = pd.Series([s[3:] for s in idx.index.get_level_values(1)], index=idx.index)
        s_base = S.stack().reindex(pd.MultiIndex.from_arrays([idx.index.get_level_values(0), base])).to_numpy()
        s_quote = S.stack().reindex(pd.MultiIndex.from_arrays([idx.index.get_level_values(0), quote])).to_numpy()
        out[f"base_strength_{k}"] = s_base
        out[f"quote_strength_{k}"] = s_quote
        out[f"strength_diff_{k}"] = s_base - s_quote

    # beta cross-section & corrélation à l'or (par symbole, sur sa propre séquence -> robuste aux trous)
    mkt = long.groupby("ts")["ret_1"].mean()
    xau = long.loc[long["symbol"] == "XAUUSD", ["ts", "ret_1"]].set_index("ts")["ret_1"].dropna()
    w = cfg["beta_w"]
    beta = pd.Series(index=long.index, dtype=float)
    corr = pd.Series(index=long.index, dtype=float)
    for _, g in long.groupby("symbol"):
        gg = g.set_index("ts")["ret_1"]
        mm = mkt.reindex(gg.index)
        b = gg.rolling(w, min_periods=w).cov(mm) / mm.rolling(w, min_periods=w).var()
        beta.loc[g.index] = b.to_numpy()
        j = pd.concat([gg.rename("a"), xau.rename("b")], axis=1, sort=False).dropna()
        if len(j) > 2:
            c = j["a"].rolling(w, min_periods=max(24, w // 2)).corr(j["b"])
            corr.loc[g.index] = c.reindex(gg.index).to_numpy()
    out["beta_cs"] = beta.to_numpy()
    out["corr_xau"] = corr.to_numpy()
    return out.reset_index()


# --------------------------------------------------------------------------- #
#  Famille 6 : multi-échelle 1h -> 4h (4h uniquement)
# --------------------------------------------------------------------------- #
def _multiscale(panel_1h: pd.DataFrame) -> pd.DataFrame:
    d = panel_1h[["ts", "symbol", "close", "volume"]].sort_values(["symbol", "ts"]).copy()
    d["ret1"] = d.groupby("symbol")["close"].pct_change(fill_method=None)
    d["bucket"] = d["ts"].dt.floor("4h")
    g = d.groupby(["symbol", "bucket"], sort=True)
    agg = g.agg(
        h1_ret_max=("ret1", "max"),
        h1_ret_min=("ret1", "min"),
        h1_vol=("ret1", "std"),
        c_last=("close", "last"),
        c_min=("close", "min"),
        c_max=("close", "max"),
        v_sum=("volume", "sum"),
        v_last=("volume", "last"),
        ts_last=("ts", "max"),
    ).reset_index()
    agg["h1_close_pos"] = (agg["c_last"] - agg["c_min"]) / (agg["c_max"] - agg["c_min"]).replace(0, np.nan)
    agg["h1_volume_share"] = agg["v_last"] / agg["v_sum"].replace(0, np.nan)
    agg["h1_session"] = (agg["ts_last"].dt.hour // 6).astype(float)
    agg = agg.rename(columns={"bucket": "ts"})
    cols = ["ts", "symbol", "h1_ret_max", "h1_ret_min", "h1_vol", "h1_close_pos", "h1_volume_share", "h1_session"]
    return agg[cols]


# --------------------------------------------------------------------------- #
#  Assemblage
# --------------------------------------------------------------------------- #
def build_features(panel: pd.DataFrame, tf: str, panel_1h: pd.DataFrame | None = None) -> pd.DataFrame:
    """Construit toutes les features d'un TF.

    panel : colonnes ts, symbol, open, high, low, close, volume, spread_bps.
    """
    if tf not in CFG:
        raise ValueError(f"tf inconnu: {tf}")
    cfg = CFG[tf]
    parts = [_per_symbol(g, cfg) for _, g in panel.groupby("symbol", sort=True)]
    long = pd.concat(parts, ignore_index=True)

    tf_feats = _time_features(long["ts"].drop_duplicates())
    long = long.merge(tf_feats, on="ts", how="left")

    cs = _cross_section(long, cfg)
    long = long.merge(cs, on=["ts", "symbol"], how="left")

    if tf == "4h":
        if panel_1h is None:
            raise ValueError("panel_1h requis pour les features multi-échelle 4h")
        ms = _multiscale(panel_1h)
        long = long.merge(ms, on=["ts", "symbol"], how="left")

    long = long.sort_values(["ts", "symbol"]).reset_index(drop=True)
    feat_cols = [c for c in long.columns if c not in ("ts", "symbol")]
    long[feat_cols] = long[feat_cols].astype(np.float32)
    return long
