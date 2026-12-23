"""Tests des features FX (phase M2 — porte G2)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.fx_features import CFG, CURRENCIES, METALS, build_features

ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / "data" / "panels"
FEATS = ROOT / "data" / "features"

CUT = pd.Timestamp("2015-03-01", tz="UTC")


@pytest.fixture(scope="module")
def sub_panel():
    d = pd.read_parquet(PANELS / "fx_1h.parquet")
    d = d[d["ts"] < pd.Timestamp("2015-04-01", tz="UTC")].reset_index(drop=True)
    return d


@pytest.fixture(scope="module")
def sub_feat(sub_panel):
    return build_features(sub_panel, "1h")


# ---------------------------------------------------------------- structure
def test_feature_count_1h(sub_feat):
    assert sub_feat.shape[1] - 2 == 96


def test_columns_present(sub_feat):
    cols = set(sub_feat.columns)
    for c in ("ret_1", "ret_720", "mom_sharpe_24", "ma_gap_24", "boll_z_168", "rsi_14",
              "vol_96", "parkinson_168", "gk_24", "spread_bps", "tickvol_z", "amihud",
              "hod_sin", "sess_london", "cs_rank_ret_24", "usd_strength_24",
              "strength_diff_168", "beta_cs", "corr_xau"):
        assert c in cols, c


def test_4h_has_multiscale_and_1h_not(sub_feat):
    assert "h1_ret_max" not in sub_feat.columns
    ms = {"h1_ret_max", "h1_ret_min", "h1_vol", "h1_close_pos", "h1_volume_share", "h1_session"}
    d4 = pd.read_parquet(PANELS / "fx_4h.parquet")
    d4 = d4[(d4["ts"] >= pd.Timestamp("2020-01-01", tz="UTC")) &
            (d4["ts"] < pd.Timestamp("2020-04-01", tz="UTC"))].reset_index(drop=True)
    d1 = d4["ts"]
    sel = []
    for t in d1.unique():
        sel.append((pd.Timestamp(t) - pd.Timedelta(hours=4), pd.Timestamp(t)))
    p1 = pd.read_parquet(PANELS / "fx_1h.parquet")
    p1 = p1[(p1["ts"] >= pd.Timestamp("2019-12-20", tz="UTC")) &
            (p1["ts"] < pd.Timestamp("2020-04-01", tz="UTC"))].reset_index(drop=True)
    f4 = build_features(d4, "4h", panel_1h=p1)
    assert ms.issubset(set(f4.columns))
    assert f4.shape[1] - 2 == 100


def test_no_duplicate_keys(sub_feat):
    assert not sub_feat.duplicated(["ts", "symbol"]).any()


def test_ts_bounds(sub_feat):
    assert sub_feat["ts"].min() >= pd.Timestamp("2015-01-01", tz="UTC")
    assert sub_feat["ts"].max() < pd.Timestamp("2015-04-01", tz="UTC")


# ---------------------------------------------------------------- formules
def test_ret_1_matches_pct_change(sub_feat):
    g = sub_feat[sub_feat["symbol"] == "EURUSD"].sort_values("ts")
    p = pd.read_parquet(PANELS / "fx_1h.parquet")
    p = p[(p["symbol"] == "EURUSD") & (p["ts"] < pd.Timestamp("2015-04-01", tz="UTC"))].sort_values("ts")
    exp = p["close"].pct_change(fill_method=None).to_numpy()
    got = g["ret_1"].to_numpy()
    assert np.allclose(got[1:], exp[1:], atol=1e-6)


def test_vol_24_matches_rolling_std(sub_feat):
    g = sub_feat[sub_feat["symbol"] == "USDJPY"].sort_values("ts")
    r = g["ret_1"].to_numpy()
    exp = pd.Series(r).rolling(24).std().to_numpy()
    assert np.allclose(g["vol_24"].to_numpy(), exp, atol=1e-7, equal_nan=True)


def test_rsi_bounds(sub_feat):
    x = sub_feat["rsi_14"].dropna()
    assert (x >= 0).all() and (x <= 100).all()


def test_bb_pos_bounds(sub_feat):
    x = sub_feat["bb_pos_24"].dropna()
    assert (x >= 0).all() and (x <= 1).all()


def test_vols_nonnegative(sub_feat):
    for c in ("vol_24", "parkinson_24", "gk_24"):
        x = sub_feat[c].dropna()
        assert (x >= 0).all(), c


def test_vol_ratio_identity(sub_feat):
    a, b = CFG["1h"]["vol_ratio"]
    x = sub_feat[["vol_24", "vol_168"]] if (a == 24 and b == 168) else None
    assert x is not None
    m = x.dropna()
    assert np.allclose(sub_feat.loc[m.index, "vol_ratio"], m["vol_24"] / m["vol_168"], rtol=1e-5)


# ---------------------------------------------------------------- cross-section
def test_cs_rank_between_0_and_1(sub_feat):
    x = sub_feat["cs_rank_ret_24"].dropna()
    assert (x > 0).all() and (x <= 1).all()


def test_cs_z_zero_mean(sub_feat):
    d = sub_feat.dropna(subset=["cs_z_ret_24"]).groupby("ts")["cs_z_ret_24"].mean()
    assert np.allclose(d.to_numpy(), 0.0, atol=1e-5)


def test_cs_dispersion_constant_per_date(sub_feat):
    d = sub_feat.dropna(subset=["cs_dispersion_24"]).groupby("ts")["cs_dispersion_24"].nunique()
    assert (d == 1).all()


def test_strength_diff_identity(sub_feat):
    x = sub_feat.dropna(subset=["strength_diff_24", "base_strength_24", "quote_strength_24"])
    assert np.allclose(x["strength_diff_24"], x["base_strength_24"] - x["quote_strength_24"], atol=1e-6)


def test_usd_strength_definition(sub_feat):
    """Vérifie usd_strength = moyenne signée des retours 24 h des paires USD."""
    d = sub_feat.dropna(subset=["ret_24"])
    dts = d["ts"].unique()[50]
    row = d[d["ts"] == dts]
    usd = 0.0
    n = 0
    for _, r in row.iterrows():
        s = r["symbol"]
        if s in METALS or len(s) != 6:
            continue
        if s.startswith("USD"):
            usd += r["ret_24"]; n += 1
        elif s.endswith("USD"):
            usd -= r["ret_24"]; n += 1
    exp = usd / n
    got = row["usd_strength_24"].iloc[0]
    assert abs(got - exp) < 1e-4


def test_metals_strength_nan():
    p = pd.read_parquet(PANELS / "fx_1h.parquet")
    p = p[(p["ts"] < pd.Timestamp("2015-04-01", tz="UTC"))].reset_index(drop=True)
    f = build_features(p, "1h")
    m = f[f["symbol"].isin(METALS)]
    assert m["strength_diff_24"].isna().all()


def test_beta_and_corr_bounds(sub_feat):
    b = sub_feat["beta_cs"].dropna()
    c = sub_feat["corr_xau"].dropna()
    assert b.abs().quantile(0.99) < 20
    assert (c >= -1).all() and (c <= 1).all()


# ---------------------------------------------------------------- temps
def test_time_features_consistency(sub_feat):
    t = sub_feat.drop_duplicates("ts").copy()
    s = t["hod_sin"] ** 2 + t["hod_cos"] ** 2
    assert np.allclose(s.to_numpy(), 1.0)
    sess = t[["sess_asia", "sess_london", "sess_ny"]].sum(axis=1)
    assert (sess >= 1).all()
    assert ((t["dow_1"] + t["dow_2"] + t["dow_3"] + t["dow_4"]) <= 1).all()


# ---------------------------------------------------------------- causalité
def test_no_lookahead_future_shock(sub_panel):
    """Choc sur les données > CUT : aucune feature <= CUT ne doit changer."""
    a = build_features(sub_panel, "1h")
    b_panel = sub_panel.copy()
    fut = b_panel["ts"] > CUT
    b_panel.loc[fut, ["open", "high", "low", "close"]] *= 1.7
    b_panel.loc[fut, "volume"] *= 5.0
    b_panel.loc[fut, "spread_bps"] *= 2.5
    b = build_features(b_panel, "1h")
    fa = a[a["ts"] <= CUT].sort_values(["ts", "symbol"]).reset_index(drop=True)
    fb = b[b["ts"] <= CUT].sort_values(["ts", "symbol"]).reset_index(drop=True)
    cols = [c for c in a.columns if c not in ("ts", "symbol")]
    na = fa[cols].to_numpy(dtype=float)
    nb = fb[cols].to_numpy(dtype=float)
    assert np.array_equal(np.isnan(na), np.isnan(nb))
    m = ~np.isnan(na)
    assert np.array_equal(na[m], nb[m])


def test_no_lookahead_future_rows_removed(sub_panel):
    """Supprimer les lignes > CUT ne change rien aux features <= CUT."""
    a = build_features(sub_panel, "1h")
    b = build_features(sub_panel[sub_panel["ts"] <= CUT].reset_index(drop=True), "1h")
    fa = a[a["ts"] <= CUT].sort_values(["ts", "symbol"]).reset_index(drop=True)
    fb = b.sort_values(["ts", "symbol"]).reset_index(drop=True)
    cols = [c for c in a.columns if c not in ("ts", "symbol")]
    na = fa[cols].to_numpy(dtype=float)
    nb = fb[cols].to_numpy(dtype=float)
    m = ~np.isnan(na)
    assert np.array_equal(np.isnan(na), np.isnan(nb))
    assert np.array_equal(na[m], nb[m])


# ---------------------------------------------------------------- warm-up / parquet
def test_warmup_nan(sub_feat):
    g = sub_feat[sub_feat["symbol"] == "EURUSD"].sort_values("ts")
    assert g["ret_24"].iloc[:24].isna().all()
    assert g["ret_24"].iloc[24:].notna().all()


def test_feature_parquet_schema():
    p = FEATS / "fx_1h_features.parquet"
    assert p.exists(), "lancer tools/build_features.py"
    f = pd.read_parquet(p, columns=["ts", "symbol", "ret_1", "vol_24"])
    assert len(f) == 1_856_977
    assert f["symbol"].nunique() == 25
    assert str(f["ret_1"].dtype) == "float32"
    assert not f.duplicated(["ts", "symbol"]).any()
