import pandas as pd

from approaches.a9_lecteur.src.news import (
    NewsItem,
    aggregate_daily,
    match_symbols,
    news_feature_frame,
    parse_gdelt_artlist,
    parse_rss,
)


def test_timestamp_strictly_prior():
    items = [
        NewsItem(pd.Timestamp("2025-12-31 12:00", tz="UTC"), "Bitcoin surges after ETF approval"),
        NewsItem(pd.Timestamp("2026-01-01 10:00", tz="UTC"), "Bitcoin crashes as whales dump"),
    ]
    agg = aggregate_daily(items)
    bars = pd.date_range("2025-12-31", "2026-01-03", freq="D", tz="UTC")
    frame = news_feature_frame(agg, bars, symbols=["BTCUSDT", "MARKET"], lag_days=1)

    # news du 31/12 -> utilisable à la barre du 01/01 seulement
    assert frame.loc["2025-12-31", "BTCUSDT"] == 0.0
    assert frame.loc["2026-01-01", "BTCUSDT"] > 0.0
    # news du 01/01 10:00 -> jamais utilisée pour la barre du 01/01 00:00
    assert frame.loc["2026-01-02", "BTCUSDT"] < 0.0
    assert frame.loc["2026-01-03", "BTCUSDT"] == 0.0

    # une news future ne modifie aucune barre passée
    extra = items + [NewsItem(pd.Timestamp("2026-01-03 23:59", tz="UTC"), "Ethereum rally")]
    frame2 = news_feature_frame(aggregate_daily(extra), bars, symbols=["BTCUSDT", "MARKET"], lag_days=1)
    pd.testing.assert_frame_equal(frame.loc[:"2026-01-03"], frame2.loc[:"2026-01-03"])


def test_mapping_ticker_to_symbol():
    assert match_symbols("Bitcoin and ETH rally while SOL stays flat") == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    assert match_symbols("A solution for link problems") == []
    assert match_symbols("Chainlink and $BTC") == ["BTCUSDT", "LINKUSDT"]
    assert match_symbols("BTCUSDT perpetual funding") == ["BTCUSDT"]
    assert match_symbols("Ethereum staking yields rise") == ["ETHUSDT"]
    assert match_symbols("Unknown coin XYZ pumps") == []
    assert match_symbols("eth lowercase is ignored") == []


def test_daily_aggregation():
    day = pd.Timestamp("2026-01-05", tz="UTC")
    items = [
        NewsItem(day + pd.Timedelta(hours=1), "Bitcoin surges"),
        NewsItem(day + pd.Timedelta(hours=2), "Bitcoin crashes"),
        NewsItem(day + pd.Timedelta(hours=3), "Ethereum rally and record high"),
        NewsItem(day + pd.Timedelta(hours=4), "Market wraps"),
    ]
    agg = aggregate_daily(items)
    assert set(agg.columns) == {"date", "symbol", "score", "n"}
    assert (agg.groupby(["date", "symbol"]).size() == 1).all()
    btc = agg[(agg["symbol"] == "BTCUSDT")].iloc[0]
    eth = agg[(agg["symbol"] == "ETHUSDT")].iloc[0]
    mkt = agg[(agg["symbol"] == "MARKET")].iloc[0]
    assert int(btc["n"]) == 2 and abs(float(btc["score"])) < 1e-9
    assert int(eth["n"]) == 1 and float(eth["score"]) > 0.0
    assert int(mkt["n"]) == 4
    assert agg["score"].between(-1.0, 1.0).all()
    assert agg["date"].nunique() == 1

    empty = aggregate_daily([])
    assert len(empty) == 0 and list(empty.columns) == ["date", "symbol", "score", "n"]


def test_parsers_gdelt_and_rss():
    payload = {
        "articles": [
            {"title": "Bitcoin surges", "seendate": "20260102T030405Z", "domain": "example.com"},
            {"title": "", "seendate": "20260102T030405Z"},
            {"title": "Bad date", "seendate": "not-a-date"},
        ]
    }
    parsed = parse_gdelt_artlist(payload)
    assert len(parsed) == 1
    assert parsed[0].ts == pd.Timestamp("2026-01-02 03:04:05", tz="UTC")
    assert parsed[0].title == "Bitcoin surges"

    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>t</title>
      <item><title>Ethereum rallies</title>
        <link>https://example.com/a</link>
        <pubDate>Thu, 01 Jan 2026 12:30:00 +0000</pubDate></item>
      <item><title>No date item</title></item>
    </channel></rss>"""
    rss_items = parse_rss(xml)
    assert len(rss_items) == 1
    assert rss_items[0].ts == pd.Timestamp("2026-01-01 12:30:00", tz="UTC")
    assert rss_items[0].title == "Ethereum rallies"
    assert parse_rss("<not xml") == []
