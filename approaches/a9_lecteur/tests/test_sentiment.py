import numpy as np
import pandas as pd
import pytest

from approaches.a9_lecteur.src.sentiment import (
    center_score,
    daily_fng_series,
    fng_features,
    lexicon_score,
    load_fng_csv,
    parse_fng_json,
    rolling_zscore,
)


def test_center_score_and_lexicon_bounded():
    s = center_score(pd.Series([-100.0, 0.0, 50.0, 100.0, 250.0]))
    assert s.between(-1.0, 1.0).all()
    assert s.iloc[0] == -1.0 and s.iloc[2] == 0.0 and s.iloc[3] == 1.0 and s.iloc[4] == 1.0

    texts = [
        "", "   ", "Bitcoin surges after ETF approval", "Exchange hacked, funds stolen",
        "not bullish at all", "no crash here", "mixed rally and crash", "plain headline",
        "SEC sues exchange over fraud", "Massive inflow and record high", "a" * 1000,
    ]
    for t in texts:
        sc = lexicon_score(t)
        assert -1.0 <= sc <= 1.0
    assert lexicon_score("") == 0.0
    assert lexicon_score("plain headline") == 0.0


def test_lexicon_polarity_and_negation():
    assert lexicon_score("Bitcoin surges after ETF approval") > 0.0
    assert lexicon_score("Exchange hacked, funds stolen") < 0.0
    assert lexicon_score("not bullish") < 0.0
    assert lexicon_score("no crash") > 0.0
    assert lexicon_score("Bitcoin crashes as whales dump") < 0.0


def test_parse_fng_json_sorted_deduped():
    payload = {
        "data": [
            {"value": "30", "timestamp": "1704240000", "value_classification": "Fear"},
            {"value": "60", "timestamp": "1704153600", "value_classification": "Greed"},
            {"value": "55", "timestamp": "1704240000", "value_classification": "Greed"},
            {"value": "bad", "timestamp": "x"},
        ]
    }
    df = parse_fng_json(payload)
    assert list(df.columns) == ["ts", "value"]
    assert len(df) == 2
    assert df["ts"].is_monotonic_increasing
    assert df["ts"].dt.tz is not None
    assert df.iloc[-1]["value"] == 55.0

    s = load_fng_csv("approaches/a9_lecteur/data/fng_history.csv")
    assert s.index.is_monotonic_increasing
    assert s.between(0, 100).all()
    assert str(s.index.max().date()) == "2026-05-31"
    assert len(s) >= 3000


def test_daily_aggregation_ffill_and_features(fng_series, bar_dates):
    # trou de 3 jours : la série quotidienne doit reporter la dernière valeur connue
    fng = fng_series.drop(fng_series.index[100:103])
    daily = daily_fng_series(fng, start=fng.index.min(), end=fng.index.max())
    assert daily.notna().all()
    assert len(daily) == len(pd.date_range(fng.index.min(), fng.index.max(), freq="D", tz="UTC"))
    gap_idx = pd.DatetimeIndex([fng.index[99]]).normalize()[0] + pd.Timedelta(days=1)
    assert daily.loc[gap_idx] == fng.iloc[99]

    feat = fng_features(fng, bar_dates, lag_days=1)
    assert feat.index.equals(bar_dates)
    assert list(feat.columns) == ["fng_value", "fng_score", "fng_smooth", "fng_z", "fng_delta7"]
    assert feat["fng_score"].between(-1.0, 1.0).all()
    assert feat["fng_smooth"].between(-1.0, 1.0).dropna().all()
    assert feat.loc["2024-06-01":, ["fng_value", "fng_score", "fng_smooth", "fng_z"]].notna().all().all()

    # z-score causal
    z = rolling_zscore(feat["fng_smooth"], window=60, min_periods=30)
    assert z.loc["2024-06-01":].notna().all()
    assert abs(float(z.mean())) < 1.0


def test_fng_strict_lag_semantics():
    idx = pd.date_range("2025-01-01", "2025-01-20", freq="D", tz="UTC")
    vals = [float(v) for v in range(20, 30)] + [float(v) for v in range(80, 90)]
    fng = pd.Series(vals, index=idx)
    bars = pd.date_range("2025-01-05", "2025-01-20", freq="D", tz="UTC")
    feat = fng_features(fng, bars, smooth_window=2, z_window=5, z_min_periods=3, lag_days=1)
    # la valeur publiée le 11 (80) n'est vue qu'à la barre du 12
    assert feat.loc["2025-01-11", "fng_value"] == 29.0
    assert feat.loc["2025-01-12", "fng_value"] == 80.0
    # aucune feature ne doit être NaN après le warm-up (delta7 demande 7 jours)
    assert feat.loc["2025-01-08":, ["fng_value", "fng_score", "fng_smooth", "fng_z"]].notna().all().all()
    assert feat.loc["2025-01-15":, "fng_delta7"].notna().all()
