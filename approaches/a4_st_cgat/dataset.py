"""A4 ST-CGAT — dataset DEV 4h : features élaguées (|r|>0,90 retirés) + exogènes causales + régime.

Tout est construit sur DEV (ts ≤ 2021-12-31). Le hold-out n'est jamais chargé.
Cache : data/a4/dataset_4h.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.diag_common import build_labels_ext, load_features_dev, load_panel_dev  # noqa: E402

CACHE = ROOT / "data" / "a4" / "dataset_4h.npz"
HZ = (12, 30, 60)  # 4h bars : 48 h, 5 j, 10 j

CURRENCY_YIELD = {
    "USD": "us10",
    "EUR": "ea10",
    "JPY": "jp10",
    "GBP": "gb10",
    "CHF": "ch10",
    "CAD": "ca10",
    "AUD": "au10",
    "NZD": "nz10",
}
CURRENCY_COT = {
    "USD": "cot_USD_INDEX",
    "EUR": "cot_EUR",
    "JPY": "cot_JPY",
    "GBP": "cot_GBP",
    "CHF": "cot_CHF",
    "CAD": "cot_CAD",
    "AUD": "cot_AUD",
    "NZD": "cot_NZD",
    "XAU": "cot_GOLD",
    "XAG": "cot_SILVER",
}


def _read_val_csv(path: Path, lag_days: int) -> pd.Series:
    d = pd.read_csv(path)
    d.columns = ["date", "value"]
    d["date"] = pd.to_datetime(d["date"]) + pd.Timedelta(days=lag_days)
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna().drop_duplicates("date", keep="last").sort_values("date")
    return pd.Series(d["value"].to_numpy(), index=pd.DatetimeIndex(d["date"]))


def load_exog_daily() -> pd.DataFrame:
    """Séries exogènes disponibles (date de disponibilité = date d'observation + décalage)."""
    raw = ROOT / "data" / "exog" / "raw"
    cols: dict[str, pd.Series] = {}
    for sid, name in (
        ("fred_DGS2", "us2"),
        ("fred_DGS10", "us10"),
        ("fred_VIXCLS", "vix"),
        ("fred_DTWEXBGS", "dxy"),
        ("fred_IRLTLT01DEM156N", "de10"),
        ("fred_IRLTLT01JPM156N", "jp10"),
        ("fred_IRLTLT01GBM156N", "gb10"),
        ("fred_IRLTLT01CHM156N", "ch10"),
        ("fred_IRLTLT01CAM156N", "ca10"),
        ("fred_IRLTLT01AUM156N", "au10"),
        ("fred_IRLTLT01NZM156N", "nz10"),
        ("fred_IRLTLT01EZM156N", "ea10"),
    ):
        lag = 1 if sid in ("fred_DGS2", "fred_DGS10", "fred_VIXCLS", "fred_DTWEXBGS") else 45
        cols[name] = _read_val_csv(raw / f"{sid}.csv", lag)
    for nm, fname in (
        ("spx", "skuld_SP500_proxy.csv"),
        ("gold", "skuld_GOLD.csv"),
        ("silver", "skuld_SILVER.csv"),
        ("wti", "skuld_WTI.csv"),
        ("brent", "skuld_BRENT.csv"),
        ("copper", "skuld_COPPER.csv"),
    ):
        cols[nm] = _read_val_csv(raw / fname, 1)
    # COT (disponible à available_at, déjà lundi 00:00 UTC)
    cot = pd.read_parquet(raw / "cot_currencies.parquet")
    for k, g in cot.groupby("key"):
        s = pd.Series(g["noncomm_net_oi"].to_numpy(), index=pd.DatetimeIndex(g["available_at"]))
        cols[f"cot_{k}"] = s[~s.index.duplicated(keep="last")].sort_index()
    ex = pd.DataFrame(cols).sort_index()
    # alignement causal sur les timestamps 4h : ffill (valeur dispo ≤ ts)
    return ex


def load_exog_for_dates(dates: np.ndarray) -> pd.DataFrame:
    ex = load_exog_daily()
    idx = pd.DatetimeIndex(dates)
    return ex.reindex(idx.union(ex.index)).ffill().reindex(idx)


def _sym_currencies(sym: str) -> tuple[str, str]:
    return sym[:3], sym[3:]


def build(match_meta: bool = True) -> dict:
    meta, feat_cols, Xn = load_features_dev("4h", normalize=True)
    dates = np.sort(meta["ts"].unique())
    symbols = sorted(meta["symbol"].unique().tolist())
    Dn, S = len(dates), len(symbols)
    dp = np.searchsorted(dates, meta["ts"].to_numpy())
    smap = {s: i for i, s in enumerate(symbols)}
    sidx = meta["symbol"].map(smap).to_numpy()

    # ---------------- élagage des doublons |r|>0,90
    cm = np.corrcoef(Xn.T.astype(np.float64))
    np.fill_diagonal(cm, 0.0)
    pairs = [
        (i, j, abs(float(cm[i, j])))
        for i in range(len(feat_cols))
        for j in range(i + 1, len(feat_cols))
        if abs(cm[i, j]) > 0.90
    ]
    pairs.sort(key=lambda x: -x[2])
    # priorité = |IC| moyen (a2_ic_4h) : on retire la moins informative des deux
    ic = json.loads((ROOT / "reports" / "diag" / "a2_ic_4h.json").read_text(encoding="utf-8"))
    hs = ic["hs"]
    info = np.zeros(len(feat_cols))
    for h in hs:
        info += np.abs(np.array(ic["ic_l1cs"][str(h)]["mean"]))
    alive = np.ones(len(feat_cols), dtype=bool)
    dropped = []
    for i, j, _r in pairs:
        if alive[i] and alive[j]:
            drop = j if info[j] < info[i] else i
            alive[drop] = False
            dropped.append(feat_cols[drop])
    keep = np.where(alive)[0]
    keep_cols = [feat_cols[i] for i in keep]
    Xn = Xn[:, keep]
    F = len(keep_cols)

    Xmat = np.zeros((Dn, S, F), dtype=np.float32)
    Xmat[dp, sidx] = Xn
    present = np.zeros((Dn, S), dtype=bool)
    present[dp, sidx] = True

    # ---------------- panneau (close, spread) sur les mêmes dates
    p = load_panel_dev("4h")
    pl_dp = np.searchsorted(dates, p["ts"].to_numpy())
    pl_s = p["symbol"].map(smap).to_numpy()
    close = np.full((Dn, S), np.nan, dtype=np.float32)
    spread = np.full((Dn, S), np.nan, dtype=np.float32)
    okp = np.isfinite(pl_s)
    close[pl_dp[okp], pl_s[okp].astype(int)] = p["close"].to_numpy(dtype=np.float32)[okp]
    spread[pl_dp[okp], pl_s[okp].astype(int)] = p["spread_bps"].to_numpy(dtype=np.float32)[okp]
    present &= np.isfinite(close)

    # ---------------- labels L1cs (plancher σ q10) + rendements forward par symbole
    lab = build_labels_ext("4h", hs=HZ)
    lmap = lab.set_index(["ts", "symbol"])
    mi = pd.MultiIndex.from_arrays([meta["ts"].to_numpy(), meta["symbol"].to_numpy()])
    Y = {}
    for h in HZ:
        v = lmap[f"l1cs_{h}"].reindex(mi).to_numpy(dtype=np.float32)
        Ym = np.full((Dn, S), np.nan, dtype=np.float32)
        Ym[dp, sidx] = v
        Y[h] = Ym

    FWD = {}
    for h in HZ:
        fw = np.full((Dn, S), np.nan, dtype=np.float32)
        for s in symbols:
            m = meta["symbol"].to_numpy() == s
            idx = dp[m]
            c = close[idx, smap[s]]
            f = np.full(len(idx), np.nan, dtype=np.float32)
            if len(idx) > h:
                f[: len(idx) - h] = c[h:] / c[: len(idx) - h] - 1.0
            fw[idx, smap[s]] = f
        FWD[h] = fw

    # ---------------- exogènes
    ex = load_exog_for_dates(dates)

    # yields / cot par devise
    def _col(name):
        return ex[name].to_numpy(dtype=np.float64) if name in ex.columns else np.full(Dn, np.nan)

    yield_c = {c: _col(y) for c, y in CURRENCY_YIELD.items()}
    cot_c = {c: _col(cn) for c, cn in CURRENCY_COT.items()}

    def _inst_matrix(fn):
        M = np.zeros((Dn, S), dtype=np.float64)
        for i, sym in enumerate(symbols):
            b, q = _sym_currencies(sym)
            M[:, i] = fn(b, q)
        return M

    def carry_fn(b, q):
        yb = yield_c.get(b, np.zeros(Dn))
        yq = yield_c.get(q, np.zeros(Dn))
        if b in ("XAU", "XAG"):
            return np.zeros(Dn)
        return yb - yq

    def cot_fn(b, q):
        cb = cot_c.get(b, np.zeros(Dn))
        cq = cot_c.get(q, np.zeros(Dn))
        return cb - cq

    carry = _inst_matrix(carry_fn)
    cot_inst = _inst_matrix(cot_fn)

    def _zs(M):
        """z-score cross-section par date (sur instruments présents), ±3, NaN→0."""
        Mc = M.copy()
        Mc[~present] = np.nan
        mu = np.nanmean(np.where(np.isfinite(Mc), Mc, np.nan), axis=1, keepdims=True)
        sd = np.nanstd(np.where(np.isfinite(Mc), Mc, np.nan), axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = (Mc - mu) / np.where(sd > 0, sd, np.nan)
        Z = np.clip(Z, -3, 3)
        return np.nan_to_num(Z, nan=0.0).astype(np.float32)

    carry_chg = carry - pd.DataFrame(carry).shift(30).to_numpy()
    cot_chg = cot_inst - pd.DataFrame(cot_inst).shift(30).to_numpy()
    exog_inst = np.stack([_zs(carry), _zs(carry_chg), _zs(cot_inst), _zs(cot_chg)], axis=-1)  # (Dn,S,4)
    exog_names = ["x_carry", "x_carry_chg30", "x_cot", "x_cot_chg30"]

    # ---------------- features de régime globales NORMALES (non centrées)
    close_df = pd.DataFrame(close, columns=symbols)
    ret1 = close_df.pct_change(fill_method=None)
    rv = ret1.abs().mean(axis=1).rolling(24).mean()
    ret24 = close_df.pct_change(24, fill_method=None)
    disp24 = ret24.std(axis=1).rolling(6).mean()
    basket = ret1.mean(axis=1)
    corr = ret1.apply(lambda col: col.rolling(96).corr(basket)).mean(axis=1)
    spmed = pd.DataFrame(spread, columns=symbols).median(axis=1)
    vix = ex["vix"].to_numpy(dtype=np.float64)
    dxy = ex["dxy"].to_numpy(dtype=np.float64)
    spx = ex["spx"].to_numpy(dtype=np.float64)
    gold = ex["gold"].to_numpy(dtype=np.float64)
    wti = ex["wti"].to_numpy(dtype=np.float64)
    us10, us2 = ex["us10"].to_numpy(dtype=np.float64), ex["us2"].to_numpy(dtype=np.float64)
    hr = pd.DatetimeIndex(dates).hour.to_numpy()
    reg = pd.DataFrame(
        {
            "rv_basket": rv.to_numpy(),
            "disp24": disp24.to_numpy(),
            "corr_basket": corr.to_numpy(),
            "spread_med": spmed.to_numpy(),
            "vix_log": np.log(np.where(vix > 0, vix, np.nan)),
            "vix_chg5": pd.Series(np.log(vix)).diff(30).to_numpy(),
            "dxy_ret5": pd.Series(np.log(dxy)).diff(30).to_numpy(),
            "us_slope": us10 - us2,
            "spx_ret5": pd.Series(np.log(spx)).diff(30).to_numpy(),
            "gold_ret5": pd.Series(np.log(gold)).diff(30).to_numpy(),
            "wti_ret5": pd.Series(np.log(wti)).diff(30).to_numpy(),
            "hour_sin": np.sin(2 * np.pi * hr / 24.0),
            "hour_cos": np.cos(2 * np.pi * hr / 24.0),
        }
    )
    reg_names = list(reg.columns)
    R = reg.to_numpy(dtype=np.float32)

    return {
        "dates": dates,
        "symbols": np.array(symbols),
        "feat_names": np.array(keep_cols),
        "exog_names": np.array(exog_names),
        "reg_names": np.array(reg_names),
        "X": Xmat,
        "E": exog_inst,
        "R": R,
        "present": present,
        "close": close,
        "spread": spread,
        "dropped": np.array(dropped),
        **{f"y_{h}": Y[h] for h in HZ},
        **{f"fwd_{h}": FWD[h] for h in HZ},
    }


def save_cache() -> Path:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    d = build()
    np.savez_compressed(CACHE, **d)
    print("cache →", CACHE, "F=", len(d["feat_names"]), "R=", len(d["reg_names"]), "drop=", len(d["dropped"]))
    return CACHE


def load_cache() -> dict:
    if not CACHE.exists():
        save_cache()
    z = np.load(CACHE, allow_pickle=True)
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    save_cache()
