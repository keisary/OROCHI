"""OROCHI v3 — utilitaires communs (DEV uniquement : ts ≤ 2021-12-31 23:59:59 UTC)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEV_END = pd.Timestamp("2021-12-31 23:59:59", tz="UTC")
START = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")

V3_DATA = ROOT / "data" / "v3"
V3_REPORTS = ROOT / "reports" / "v3"

TZ = {
    "london": ZoneInfo("Europe/London"),
    "ny": ZoneInfo("America/New_York"),
    "tokyo": ZoneInfo("Asia/Tokyo"),
    "berlin": ZoneInfo("Europe/Berlin"),
    "sydney": ZoneInfo("Australia/Sydney"),
    "zurich": ZoneInfo("Europe/Zurich"),
    "toronto": ZoneInfo("America/Toronto"),
    "auckland": ZoneInfo("Pacific/Auckland"),
}

# nouveau panneau v3 (39 instruments) : symboles v2 (FX+métaux) + codes SKULD (indices, commodités)
NEW_CODES = [
    "USA500.IDX-USD",
    "USATECH.IDX-USD",
    "USA30.IDX-USD",
    "DEU.IDX-EUR",
    "GBR.IDX-GBP",
    "FRA.IDX-EUR",
    "EUS.IDX-EUR",
    "JPN.IDX-JPY",
    "AUS.IDX-AUD",
    "BRENT.CMD-USD",
    "LIGHT.CMD-USD",
    "COPPER.CMD-USD",
    "GAS.CMD-USD",
    "XPT.CMD-USD",
]
IDX_CODES = NEW_CODES[:9]
CMD_CODES = NEW_CODES[9:]

# fuseau local pertinent pour le profil horaire du spread
LOCAL_TZ_FOR: dict[str, str] = {
    **dict.fromkeys(
        (
            "EURUSD",
            "GBPUSD",
            "EURGBP",
            "EURCHF",
            "GBPCHF",
            "EURJPY",
            "GBPJPY",
            "CHFJPY",
            "AUDJPY",
            "CADJPY",
            "EURCAD",
            "EURAUD",
            "EURNZD",
            "GBPAUD",
            "GBPCAD",
            "AUDCAD",
            "AUDNZD",
            "USDCAD",
            "USDCHF",
        ),
        "london",
    ),
    "USDJPY": "tokyo",
    "AUDUSD": "sydney",
    "NZDUSD": "auckland",
    "USDSGD": "tokyo",
    "XAUUSD": "ny",
    "XAGUSD": "ny",
    "USA500.IDX-USD": "ny",
    "USATECH.IDX-USD": "ny",
    "USA30.IDX-USD": "ny",
    "DEU.IDX-EUR": "berlin",
    "GBR.IDX-GBP": "london",
    "FRA.IDX-EUR": "berlin",
    "EUS.IDX-EUR": "berlin",
    "JPN.IDX-JPY": "tokyo",
    "AUS.IDX-AUD": "sydney",
    "BRENT.CMD-USD": "london",
    "LIGHT.CMD-USD": "ny",
    "COPPER.CMD-USD": "london",
    "GAS.CMD-USD": "ny",
    "XPT.CMD-USD": "ny",
}


def ensure_dirs() -> None:
    V3_DATA.mkdir(parents=True, exist_ok=True)
    V3_REPORTS.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "features", "labels", "event_studies"):
        (ROOT / "v3" / sub).mkdir(parents=True, exist_ok=True)


def nw_tstat(x: np.ndarray, lag: int = 1) -> float:
    """t-stat Newey-West (HAC) d'une série de rendements d'événements (une obs / événement)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    xc = x - x.mean()
    g0 = float((xc**2).mean())
    s = g0
    for k in range(1, lag + 1):
        gk = float((xc[k:] * xc[:-k]).mean())
        s += 2.0 * (1.0 - k / (lag + 1.0)) * gk
    se = np.sqrt(max(s, 1e-18) / n)
    return float(x.mean() / se)


def sign_years(x: np.ndarray, years: np.ndarray) -> dict:
    """Stabilité par année : moyenne par année et nombre d'années de même signe que la moyenne globale."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, years = x[ok], np.asarray(years)[ok]
    if len(x) == 0:
        return {"years": {}, "n_pos_years": 0, "n_years": 0, "stable": False}
    m = x.mean()
    ys = {}
    pos = 0
    for y in sorted(set(years.tolist())):
        my = x[years == y].mean()
        ys[int(y)] = float(my)
        if np.sign(my) == np.sign(m):
            pos += 1
    return {"years": ys, "n_pos_years": pos, "n_years": len(ys), "stable": pos >= max(5, len(ys) - 2)}


def stats_block(gross_bps: np.ndarray, cost_bps: np.ndarray, years: np.ndarray, lag: int = 1) -> dict:
    """Bloc de statistiques commun : brut, net, stress ×2, t NW, n, stabilité annuelle."""
    g = np.asarray(gross_bps, float)
    c = np.asarray(cost_bps, float)
    ok = np.isfinite(g) & np.isfinite(c)
    g, c, y = g[ok], c[ok], np.asarray(years)[ok]
    net = g - c
    net2 = g - 2.0 * c
    if len(g) < 10:
        return {"n": len(g)}
    return {
        "n": len(g),
        "gross_bps": float(g.mean()),
        "cost_bps": float(c.mean()),
        "net_bps": float(net.mean()),
        "net_stress2_bps": float(net2.mean()),
        "t_gross": nw_tstat(g, lag),
        "t_net": nw_tstat(net, lag),
        "t_net2": nw_tstat(net2, lag),
        "hit_net": float((net > 0).mean()),
        "years": sign_years(net, y),
    }


def load_v3_panel() -> pd.DataFrame:
    """Panneau v3 DEV (long) : ts (UTC), symbol, OHLC mid, volume, bid_close, ask_close, spread, spread_bps."""
    p = V3_DATA / "panel_1h_dev.parquet"
    d = pd.read_parquet(p)
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    d = d[d["ts"] <= DEV_END].copy()
    return d.sort_values(["symbol", "ts"]).reset_index(drop=True)


def close_matrix(panel: pd.DataFrame, symbols: list[str] | None = None) -> pd.DataFrame:
    """Matrice des closes (index ts UTC naïf, colonnes symboles)."""
    d = panel
    if symbols is not None:
        d = d[d["symbol"].isin(symbols)]
    ts = d["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    m = d.assign(tsn=ts).pivot(index="tsn", columns="symbol", values="close").sort_index()
    return m


def spread_matrix(panel: pd.DataFrame, symbols: list[str] | None = None) -> pd.DataFrame:
    d = panel
    if symbols is not None:
        d = d[d["symbol"].isin(symbols)]
    ts = d["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    return d.assign(tsn=ts).pivot(index="tsn", columns="symbol", values="spread_bps").sort_index()


def save_json(name: str, obj: dict) -> Path:
    ensure_dirs()
    p = V3_REPORTS / name
    p.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    return p
