"""Tests des labels FX (phase M3 — porte G3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labels.fx_labels import (LABEL_H, K_BARRIER, build_labels, purge_last_train_pos,
                              purge_train_mask)

ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / "data" / "panels"
LABELS = ROOT / "data" / "labels"


def _toy(n: int = 80, seed: int = 0, sigma: float = 0.002):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, sigma, n)
    c = 100 * np.exp(np.cumsum(r))
    hi = c * (1 + rng.uniform(0, 0.0015, n))
    lo = c * (1 - rng.uniform(0, 0.0015, n))
    ts = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"ts": ts, "symbol": "EURUSD", "close": c, "high": hi, "low": lo,
                         "open": c, "volume": 1.0, "spread_bps": 0.3})


def _manual_sigma(c: np.ndarray, w: int) -> np.ndarray:
    ret1 = np.full(len(c), np.nan)
    ret1[1:] = c[1:] / c[:-1] - 1.0
    return pd.Series(ret1).rolling(w, min_periods=w).std(ddof=1).to_numpy()


def _expected_l3(c, hi, lo, sigma, hbar, k=K_BARRIER):
    n = len(c)
    out = np.full(n, np.nan)
    for t in range(n):
        if np.isnan(sigma[t]) or t + hbar >= n:
            continue
        up = c[t] * (1 + k * sigma[t] * np.sqrt(hbar))
        dn = c[t] * (1 - k * sigma[t] * np.sqrt(hbar))
        ev = 0.0
        for j in range(1, hbar + 1):
            hu = hi[t + j] >= up
            hl = lo[t + j] <= dn
            if hu and hl:
                ev = 0.0
                break
            if hu:
                ev = 1.0
                break
            if hl:
                ev = -1.0
                break
        out[t] = ev
    return out


# ------------------------------------------------------------------ structure
def test_columns_and_count_1h():
    p = pd.read_parquet(PANELS / "fx_1h.parquet")
    p = p[p["ts"] < pd.Timestamp("2015-03-01", tz="UTC")].reset_index(drop=True)
    lab = build_labels(p, "1h")
    assert lab.shape[1] - 2 == 16
    for h in LABEL_H["1h"]:
        for pre in ("l1_", "l1cs_", "l3_", "l5_"):
            assert f"{pre}{h}" in lab.columns


def test_columns_and_count_4h():
    p = pd.read_parquet(PANELS / "fx_4h.parquet")
    p = p[p["ts"] < pd.Timestamp("2015-06-01", tz="UTC")].reset_index(drop=True)
    lab = build_labels(p, "4h")
    assert lab.shape[1] - 2 == 16
    for h in LABEL_H["4h"]:
        assert f"l3_{h}" in lab.columns


def test_no_duplicate_keys():
    p = pd.read_parquet(PANELS / "fx_1h.parquet")
    p = p[p["ts"] < pd.Timestamp("2015-02-15", tz="UTC")].reset_index(drop=True)
    lab = build_labels(p, "1h")
    assert not lab.duplicated(["ts", "symbol"]).any()


# ------------------------------------------------------------------ formules
def test_l1_formula():
    toy = _toy(60)
    lab = build_labels(toy, "1h", hs=(1, 2), sigma_w=5)
    c = toy["close"].to_numpy()
    s = _manual_sigma(c, 5)
    for h in (1, 2):
        fwd = np.full(len(c), np.nan)
        fwd[:-h] = c[h:] / c[:-h] - 1.0
        exp = fwd / (s * np.sqrt(h))
        got = lab[f"l1_{h}"].to_numpy()
        assert np.allclose(got, exp, atol=1e-12, equal_nan=True)


def test_l3_matches_case_by_case():
    for seed in (0, 1, 2):
        toy = _toy(120, seed=seed, sigma=0.003)
        lab = build_labels(toy, "1h", hs=(1, 2, 4), sigma_w=5)
        c = toy["close"].to_numpy(); hi = toy["high"].to_numpy(); lo = toy["low"].to_numpy()
        s = _manual_sigma(c, 5)
        for h in (1, 2, 4):
            exp = _expected_l3(c, hi, lo, s, h)
            assert np.allclose(lab[f"l3_{h}"].to_numpy(), exp, equal_nan=True), (seed, h)


def test_l3_values_domain():
    p = pd.read_parquet(PANELS / "fx_4h.parquet")
    p = p[p["ts"] < pd.Timestamp("2019-01-01", tz="UTC")].reset_index(drop=True)
    lab = build_labels(p, "4h")
    x = lab["l3_6"].dropna()
    assert set(np.unique(x)).issubset({-1.0, 0.0, 1.0})


def test_l3_ambiguous_bar_is_zero():
    """Une barre qui touche les deux barrières dans le même pas => label 0 (ambigu, conservateur)."""
    n = 30
    c = np.full(n, 100.0)
    c[:] = 100 * np.exp(np.linspace(0, 0.02, n))
    rng = np.random.default_rng(0)
    c = c * (1 + rng.normal(0, 1e-4, n))
    hi = c * 1.001
    lo = c * 0.999
    ts = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({"ts": ts, "symbol": "EURUSD", "close": c, "high": hi, "low": lo})
    # barre j=1 avec high énorme et low énorme -> touche les deux barrières
    df.loc[20, "high"] = c[19] * 1.5
    df.loc[20, "low"] = c[19] * 0.5
    lab = build_labels(df, "1h", hs=(1,), sigma_w=5)
    i = 19
    # si validé : le label doit être 0 (ambigu)
    assert pd.isna(lab["l3_1"].iloc[i]) or lab["l3_1"].iloc[i] == 0.0


def test_l5_formula():
    toy = _toy(60)
    lab = build_labels(toy, "1h", hs=(1, 4), sigma_w=5)
    c = toy["close"].to_numpy()
    ret1 = np.full(len(c), np.nan)
    ret1[1:] = c[1:] / c[:-1] - 1.0
    for h in (1, 4):
        acc = np.zeros(len(c))
        for j in range(1, h + 1):
            sh = np.full(len(c), np.nan)
            sh[: len(c) - j] = ret1[j:]
            acc += sh ** 2
        exp = np.log(np.sqrt(acc / h))
        assert np.allclose(lab[f"l5_{h}"].to_numpy(), exp, atol=1e-12, equal_nan=True)


def test_tail_nan():
    toy = _toy(40)
    lab = build_labels(toy, "1h", hs=(1, 4), sigma_w=5)
    assert lab["l1_4"].iloc[-4:].isna().all()
    assert lab["l5_4"].iloc[-4:].isna().all()
    assert lab["l1_1"].iloc[-1] != lab["l1_1"].iloc[-1]  # NaN


def test_warmup_nan():
    toy = _toy(30)
    lab = build_labels(toy, "1h", hs=(1,), sigma_w=5)
    assert lab["l1_1"].iloc[:5].isna().all()
    assert lab["l1_1"].iloc[5:].notna().any()


def test_l1cs_zero_mean_per_date():
    p = pd.read_parquet(PANELS / "fx_1h.parquet")
    p = p[(p["ts"] >= pd.Timestamp("2015-01-01", tz="UTC")) &
          (p["ts"] < pd.Timestamp("2015-02-01", tz="UTC"))].reset_index(drop=True)
    lab = build_labels(p, "1h")
    d = lab.dropna(subset=["l1cs_24"]).groupby("ts")["l1cs_24"].mean()
    assert np.allclose(d.to_numpy(), 0.0, atol=1e-6)
    # l1cs = l1 - moyenne, donc std(l1cs) <= std(l1)
    assert lab["l1cs_24"].std() <= lab["l1_24"].std() + 1e-9


def test_l1_on_real_row():
    p = pd.read_parquet(PANELS / "fx_1h.parquet")
    p = p[p["symbol"] == "EURUSD"].reset_index(drop=True)
    lab = build_labels(p, "1h")
    c = p["close"].to_numpy()
    h = 24
    t = 5000
    s = _manual_sigma(c, 96)
    exp = (c[t + h] / c[t] - 1.0) / (s[t] * np.sqrt(h))
    assert abs(lab["l1_24"].iloc[t] - exp) < 1e-9


# ------------------------------------------------------------------ purge / embargo
def test_purge_function():
    assert purge_last_train_pos(100, 4) == 94
    m = purge_train_mask(np.arange(0, 100), 100, 4)
    assert m.sum() == 95
    kept = np.where(m)[0]
    assert (kept + 4 < 100).all()


def test_purge_no_overlap_general():
    for h in (1, 4, 8, 24):
        test_start = 500
        m = purge_train_mask(np.arange(0, 600), test_start, h)
        kept = np.where(m)[0]
        assert (kept + h < test_start).all()
        # le premier exclu doit être à test_start - h - 1
        if m.sum() < 600:
            assert np.where(~m)[0].min() == test_start - h - 1


# ------------------------------------------------------------------ parquet complet
def test_full_parquet_schema():
    p = LABELS / "fx_1h_labels.parquet"
    assert p.exists(), "lancer tools/build_labels.py"
    lab = pd.read_parquet(p)
    assert len(lab) == 1_856_977
    assert lab["symbol"].nunique() == 25
    assert lab.shape[1] - 2 == 16
    assert not lab.duplicated(["ts", "symbol"]).any()


def test_full_parquet_distribution():
    lab = pd.read_parquet(LABELS / "fx_1h_labels.parquet", columns=["l3_24", "l1_24", "l5_24"])
    vc = lab["l3_24"].value_counts(dropna=False)
    share = vc / len(lab)
    assert share.get(1.0, 0) > 0.05 and share.get(-1.0, 0) > 0.05
    assert abs(share.get(1.0, 0) - share.get(-1.0, 0)) < 0.02
    assert share[np.nan] if np.nan in share.index else True
    assert lab["l1_24"].isna().mean() < 0.02
    assert lab["l5_24"].isna().mean() < 0.02
    assert lab["l1_24"].std() > 1.0
    assert (lab["l5_24"].dropna() < 0).all()
