"""Lecture d'actualités horodatées (GDELT DOC, RSS) -> score par actif et par jour.

Point-in-time strict : un item publié le jour calendaire UTC ``D`` n'est utilisé
que pour les barres de date strictement postérieure (``news_feature_frame`` avec
``lag_days=1``). Aucune news future n'influence une barre passée.

Ces sources sont récentes par construction (GDELT DOC ≈ 3 derniers mois, RSS
quelques jours) : le pipeline est couvert par des tests hors ligne sur fixtures,
mais n'entre pas dans l'évaluation historique développement (fenêtre recouverte
par le hold-out).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
import re
import xml.etree.ElementTree as ET

import pandas as pd

from .sentiment import lexicon_score


@dataclass(frozen=True)
class NewsItem:
    """Un titre d'actualité horodaté (UTC)."""
    ts: pd.Timestamp
    title: str
    source: str = ""


# symbol -> (noms insensibles à la casse, tickers sensibles à la casse)
TICKER_SPEC: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "BTCUSDT": (("bitcoin",), ("BTC", "XBT")),
    "ETHUSDT": (("ethereum", "ether"), ("ETH",)),
    "SOLUSDT": (("solana",), ("SOL",)),
    "XRPUSDT": (("ripple", "xrp"), ("XRP",)),
    "DOGEUSDT": (("dogecoin",), ("DOGE",)),
    "ADAUSDT": (("cardano",), ("ADA",)),
    "BNBUSDT": (("binance coin", "bnb chain"), ("BNB",)),
    "AVAXUSDT": (("avalanche",), ("AVAX",)),
    "LINKUSDT": (("chainlink",), ("LINK",)),
    "DOTUSDT": (("polkadot",), ("DOT",)),
    "LTCUSDT": (("litecoin",), ("LTC",)),
    "TRXUSDT": (("tron",), ("TRX",)),
    "ATOMUSDT": (("cosmos",), ("ATOM",)),
    "UNIUSDT": (("uniswap",), ("UNI",)),
    "NEARUSDT": (("near protocol",), ("NEAR",)),
    "APTUSDT": (("aptos",), ("APT",)),
    "ARBUSDT": (("arbitrum",), ("ARB",)),
    "FILUSDT": (("filecoin",), ("FIL",)),
    "MATICUSDT": (("polygon",), ("MATIC",)),
    "SUIUSDT": (("sui",), ("SUI",)),
    "TONUSDT": (("toncoin",), ("TON",)),
    "SHIBUSDT": (("shiba inu",), ("SHIB",)),
}


def _to_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC")


def _alias_regex(alias: str, case_sensitive: bool, pair_suffix: bool = False) -> re.Pattern:
    esc = re.escape(alias)
    flags = 0 if case_sensitive else re.IGNORECASE
    suffix = r"(?:USDT)?" if pair_suffix else ""
    return re.compile(r"(?<![A-Za-z0-9])\$?" + esc + suffix + r"(?![A-Za-z0-9])", flags)


def _build_patterns(spec):
    patterns = []
    for symbol, (names, tickers) in spec.items():
        for name in names:
            patterns.append((symbol, _alias_regex(name, case_sensitive=False)))
        for ticker in tickers:
            patterns.append((symbol, _alias_regex(ticker, case_sensitive=True, pair_suffix=True)))
    return patterns


_DEFAULT_PATTERNS = _build_patterns(TICKER_SPEC)


def match_symbols(text: str, spec=None) -> list[str]:
    """Mappe un titre vers les symboles Binance connus (noms + tickers)."""
    patterns = _DEFAULT_PATTERNS if spec is None else _build_patterns(spec)
    text = str(text)
    found = []
    for symbol, rx in patterns:
        if symbol not in found and rx.search(text):
            found.append(symbol)
    return sorted(found)


def score_headline(title: str) -> float:
    """Score de polarité borné [-1, 1] d'un titre."""
    return lexicon_score(title)


def aggregate_daily(items, spec=None) -> pd.DataFrame:
    """Agrège les titres par (jour UTC, symbole).

    Retourne un DataFrame long [date, symbol, score, n]. ``MARKET`` est la moyenne
    de tous les titres du jour ; les autres lignes sont les symboles détectés.
    """
    rows = []
    for item in items:
        day = _to_utc(item.ts).normalize()
        score = score_headline(item.title)
        rows.append((day, "MARKET", score))
        for symbol in match_symbols(item.title, spec=spec):
            rows.append((day, symbol, score))
    if not rows:
        return pd.DataFrame(columns=["date", "symbol", "score", "n"])
    df = pd.DataFrame(rows, columns=["date", "symbol", "score"])
    agg = (df.groupby(["date", "symbol"], as_index=False)
           .agg(score=("score", "mean"), n=("score", "count")))
    agg["score"] = agg["score"].clip(-1.0, 1.0)
    return agg[["date", "symbol", "score", "n"]].sort_values(["date", "symbol"]).reset_index(drop=True)


def news_feature_frame(agg: pd.DataFrame, bar_dates, symbols=None,
                       lag_days: int = 1, smooth_window: int = 1) -> pd.DataFrame:
    """Pivote les scores quotidiens vers les dates de barres, avec décalage strict.

    Un score du jour ``D`` est utilisé pour la barre ``D + lag_days`` uniquement
    (``lag_days=1`` -> news strictement antérieure au timestamp de la barre).
    Les jours sans news valent 0 (neutre). Aucun remplissage par le futur.
    """
    if int(lag_days) < 0:
        raise ValueError("lag_days doit être >= 0")
    bar_idx = pd.DatetimeIndex(pd.to_datetime(bar_dates, utc=True)).normalize()
    if agg is None or len(agg) == 0:
        return pd.DataFrame(0.0, index=bar_idx, columns=list(symbols or []))
    a = agg.copy()
    a["date"] = pd.to_datetime(a["date"], utc=True).dt.normalize()
    wide = a.pivot_table(index="date", columns="symbol", values="score", aggfunc="mean")
    if symbols is not None:
        wide = wide.reindex(columns=list(symbols))
    start = min(wide.index.min(), bar_idx.min())
    end = max(wide.index.max(), bar_idx.max())
    cal = pd.date_range(start, end, freq="D", tz="UTC")
    wide = wide.reindex(cal).fillna(0.0)
    if int(smooth_window) > 1:
        wide = wide.rolling(int(smooth_window), min_periods=1).mean()
    if int(lag_days) > 0:
        wide = wide.shift(int(lag_days))
    out = wide.reindex(bar_idx).fillna(0.0)
    out.index.name = "ts"
    return out


def parse_gdelt_artlist(payload) -> list[NewsItem]:
    """Parse une réponse ``mode=artlist&format=json`` de GDELT DOC 2.0."""
    articles = payload.get("articles", []) if isinstance(payload, dict) else list(payload or [])
    items = []
    for art in articles:
        try:
            ts = pd.to_datetime(str(art["seendate"]), format="%Y%m%dT%H%M%SZ", utc=True)
        except (KeyError, TypeError, ValueError):
            continue
        title = str(art.get("title", "")).strip()
        if not title:
            continue
        items.append(NewsItem(ts=ts, title=title, source=str(art.get("domain", ""))))
    return items


def parse_rss(xml_text: str | bytes) -> list[NewsItem]:
    """Parse un flux RSS 2.0 (title + pubDate obligatoires, UTC)."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    items = []
    for node in root.iter("item"):
        title_el = node.find("title")
        date_el = node.find("pubDate")
        if date_el is None:
            date_el = node.find("{http://purl.org/dc/elements/1.1/}date")
        if title_el is None or not (title_el.text or "").strip():
            continue
        if date_el is None or not (date_el.text or "").strip():
            continue
        try:
            dt = parsedate_to_datetime(date_el.text.strip())
        except (TypeError, ValueError):
            continue
        if dt is None:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts = pd.Timestamp(dt).tz_convert("UTC")
        link_el = node.find("link")
        source = (link_el.text or "").strip() if link_el is not None else ""
        items.append(NewsItem(ts=ts, title=title_el.text.strip(), source=source))
    return items


def fetch_gdelt(query: str, start_utc, end_utc, maxrecords: int = 250,
                timeout: float = 30.0) -> list[NewsItem]:
    """Interroge GDELT DOC 2.0 (sans clé ; l'API limite à ~3 mois et 1 req/5 s)."""
    import requests

    params = {
        "query": query,
        "mode": "artlist",
        "maxrecords": int(maxrecords),
        "format": "json",
        "startdatetime": _to_utc(start_utc).strftime("%Y%m%d%H%M%S"),
        "enddatetime": _to_utc(end_utc).strftime("%Y%m%d%H%M%S"),
        "sort": "datedesc",
    }
    resp = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params,
                        headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
    resp.raise_for_status()
    return parse_gdelt_artlist(resp.json())


def fetch_rss(url: str, timeout: float = 30.0) -> list[NewsItem]:
    """Télécharge et parse un flux RSS sans clé API."""
    import requests

    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
    resp.raise_for_status()
    return parse_rss(resp.text)
