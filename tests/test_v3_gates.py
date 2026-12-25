"""Tests OROCHI v3 (Portes 1→3) : DST réelle, causalité (Δ futur = 0), recalcul manuel des labels."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

z = pytest.importorskip("zoneinfo")

from v3.event_studies.common import ccy_prices, load_closes_ends, local_utc_times, spread_for_ccy  # noqa: E402
from v3.event_studies.study_gating import rolling_features  # noqa: E402

V3_DATA = ROOT / "data" / "v3"


def test_dst_london_and_ny_and_tokyo():
    # Londres : BST (UTC+1) en été, GMT en hiver
    assert local_utc_times(pd.Timestamp("2015-07-01"), "london", 16, 0) == pd.Timestamp("2015-07-01 15:00")
    assert local_utc_times(pd.Timestamp("2021-01-04"), "london", 16, 0) == pd.Timestamp("2021-01-04 16:00")
    # New York : EDT (UTC-4) en été, EST (UTC-5) en hiver
    assert local_utc_times(pd.Timestamp("2015-07-01"), "ny", 10, 0) == pd.Timestamp("2015-07-01 14:00")
    assert local_utc_times(pd.Timestamp("2021-01-04"), "ny", 10, 0) == pd.Timestamp("2021-01-04 15:00")
    # Tokyo : pas de DST (UTC+9) toute l'année
    assert local_utc_times(pd.Timestamp("2015-07-01"), "tokyo", 9, 55) == pd.Timestamp("2015-07-01 00:55")
    assert local_utc_times(pd.Timestamp("2021-01-04"), "tokyo", 9, 55) == pd.Timestamp("2021-01-04 00:55")


def test_dst_switch_dates_differ():
    # la fenêtre 16:00 Londres change d'heure UTC au passage été/hiver
    mar = local_utc_times(pd.Timestamp("2015-03-30"), "london", 16, 0)  # après le 29 mars 2015 (BST)
    jan = local_utc_times(pd.Timestamp("2015-03-27"), "london", 16, 0)
    assert mar.hour == 15 and jan.hour == 16


def test_features_no_future_leakage():
    rng = np.random.default_rng(0)
    n = 420
    idx = pd.bdate_range("2018-01-01", periods=n)
    r = pd.Series(rng.normal(0, 0.01, n), index=idx)
    f1 = rolling_features(r)
    r2 = r.copy()
    k = 300
    r2.iloc[k + 1 :] = r2.iloc[k + 1 :] * 5.0  # on modifie strictement le futur
    f2 = rolling_features(r2)
    for col in ("vr5", "hurst", "pe4"):
        a, b = f1[col].to_numpy()[: k + 1], f2[col].to_numpy()[: k + 1]
        assert np.allclose(a, b, equal_nan=True), col
    # et une valeur non triviale existe bien après la fenêtre
    assert (
        np.isfinite(f1["vr5"].to_numpy()[k])
        and np.isfinite(f1["hurst"].to_numpy()[k])
        and np.isfinite(f1["pe4"].to_numpy()[k])
    )


def test_entropy_hurst_vr_sanity():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.01, 500))
    f = rolling_features(r)
    # marche aléatoire : VR(5) ≈ 1, Hurst ≈ 0.5, entropie ≈ 1
    assert abs(np.nanmean(f["vr5"]) - 1.0) < 0.5
    assert 0.35 < np.nanmean(f["hurst"]) < 0.65
    assert np.nanmean(f["pe4"]) > 0.9


GATE3_LABEL_FILES = [
    "labels_fixing_cad_tom_post4h.parquet",
    "labels_spillover_us_deu_open.parquet",
    "labels_fixing_chf_frankfurt_pre2h.parquet",
    "labels_fixing_eur_london_post4h.parquet",
    "labels_asym_eur_domestic.parquet",
]


def _every_label_file():
    files = [V3_DATA / n for n in GATE3_LABEL_FILES if (V3_DATA / n).exists()]
    if not files:
        pytest.skip("labels v3 absents (lancer v3/labels/gate3_labels.py)")
    return files


def test_labels_structure_and_recalc():
    files = _every_label_file()
    cl, sp = load_closes_ends()
    ccy = ccy_prices(cl)
    spc = spread_for_ccy(sp)
    rng = np.random.default_rng(0)
    for f in files:
        d = pd.read_parquet(f)
        assert len(d) > 20, f.name
        for col in (
            "entry_utc",
            "exit_utc",
            "gross_ret_bps",
            "cost_bps_exact",
            "net_ret_bps",
            "net_stress2_bps",
            "beats_cost",
        ):
            assert col in d.columns, (f.name, col)
        # identités comptables exactes
        assert np.allclose(d["net_ret_bps"], d["gross_ret_bps"] - d["cost_bps_exact"], atol=1e-9, equal_nan=True)
        assert np.allclose(
            d["net_stress2_bps"], d["gross_ret_bps"] - 2 * d["cost_bps_exact"], atol=1e-9, equal_nan=True
        )
        assert (d["beats_cost"] == (d["net_ret_bps"] > 0).astype(int)).all()
        # recalcul manuel sur 5 exemples
        nm = f.stem.replace("labels_", "")
        if nm == "fixing_cad_tom_post4h":
            px, spx, sign_col = ccy["CAD"], spc["CAD"], None
        elif nm == "fixing_chf_frankfurt_pre2h":
            px, spx, sign_col = ccy["CHF"], spc["CHF"], None
        elif nm in ("fixing_eur_london_post4h", "asym_eur_domestic"):
            px, spx, sign_col = ccy["EUR"], spc["EUR"], None
        elif nm == "spillover_us_deu_open":
            px, spx, sign_col = cl["DEU.IDX-EUR"], sp["DEU.IDX-EUR"], "signal"
        else:
            pytest.fail(f"label inattendu {nm}")
        idx = rng.choice(len(d), size=min(5, len(d)), replace=False)
        for i in idx:
            row = d.iloc[int(i)]
            p1 = px.reindex(pd.DatetimeIndex([row["entry_utc"]])).iloc[0]
            p2 = px.reindex(pd.DatetimeIndex([row["exit_utc"]])).iloc[0]
            g = (p2 / p1 - 1.0) * 1e4
            if sign_col:
                g = row[sign_col] * g
            c = (
                0.5
                * (
                    spx.reindex(pd.DatetimeIndex([row["entry_utc"]])).iloc[0]
                    + spx.reindex(pd.DatetimeIndex([row["exit_utc"]])).iloc[0]
                )
                + 1.0
            )
            assert np.isclose(g, row["gross_ret_bps"], atol=1e-6), (f.name, i, g, row["gross_ret_bps"])
            assert np.isclose(c, row["cost_bps_exact"], atol=1e-6), (f.name, i, c, row["cost_bps_exact"])


def test_labels_no_overlap_between_consecutive_events():
    files = [p for p in _every_label_file() if "asym" not in p.name and "spillover" not in p.name]
    for f in files:
        d = pd.read_parquet(f).sort_values("entry_utc")
        ex = pd.to_datetime(d["exit_utc"]).to_numpy()
        en = pd.to_datetime(d["entry_utc"]).to_numpy()
        assert (en[1:] >= ex[:-1]).all(), f.name  # pas de recouvrement entre événements successifs


def test_purge_rule_helper():
    # règle de purge : on ne garde que les lignes dont exit_utc <= test_start - 1h
    d = pd.read_parquet(V3_DATA / "labels_fixing_eur_london_post4h.parquet")
    test_start = pd.Timestamp("2018-01-15 00:00")
    tr = d[pd.to_datetime(d["exit_utc"]) <= test_start - pd.Timedelta(hours=1)]
    assert len(tr) > 0
    assert (pd.to_datetime(tr["exit_utc"]) <= test_start - pd.Timedelta(hours=1)).all()


def test_eur_asym_signflip_recalc_5_dates():
    """Recalcul manuel sur 5 dates réelles de la stratégie EUR asymétrie inversée (short dom + long for)."""
    path = V3_DATA / "labels_asym_eur_signflip.parquet"
    if not path.exists():
        pytest.skip("labels_asym_eur_signflip absent")
    d = pd.read_parquet(path)
    cl, sp = load_closes_ends()
    rng = np.random.default_rng(3)
    idx = rng.choice(len(d), size=min(5, len(d)), replace=False)
    for i in idx:
        row = d.iloc[int(i)]
        e_short = pd.DatetimeIndex([row["entry_short_utc"]])
        x_short = pd.DatetimeIndex([row["exit_short_utc"]])
        p8 = cl["EURUSD"].reindex(e_short).iloc[0]
        p17 = cl["EURUSD"].reindex(x_short).iloc[0]
        s8 = sp["EURUSD"].reindex(e_short).iloc[0]
        s17 = sp["EURUSD"].reindex(x_short).iloc[0]
        g_short = -(p17 / p8 - 1.0) * 1e4
        assert np.isclose(g_short, row["gross_short_dom_bps"], atol=1e-6)
        assert np.isclose(0.5 * (s8 + s17) + 1.0, row["cost_short_dom_bps"], atol=1e-6)
        # long hors session : sortie = 08:00 Berlin du jour de bourse suivant
        pn8 = np.nan
        sn8 = np.nan
        for k in range(1, 6):
            T = local_utc_times(pd.Timestamp(row["date"]) + pd.Timedelta(days=k), "berlin", 8, 0)
            if T in cl.index and np.isfinite(cl["EURUSD"].get(T, np.nan)):
                pn8 = cl["EURUSD"].get(T)
                sn8 = sp["EURUSD"].get(T, np.nan)
                break
        if np.isfinite(pn8) and np.isfinite(sn8):
            g_long = (pn8 / p17 - 1.0) * 1e4
            assert np.isclose(g_long, row["gross_long_for_bps"], atol=1e-6)
            assert np.isclose(0.5 * (s17 + sn8) + 1.0, row["cost_long_for_bps"], atol=1e-6)
            assert np.isclose(g_short + g_long, row["gross_comb_bps"], atol=1e-6)
