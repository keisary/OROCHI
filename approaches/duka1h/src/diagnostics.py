"""DUKA1H — diagnostics bruts (sans coûts) : décomposition overnight/intraday, Gao, autocorrélations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INDEX14, PERIODS_PER_YEAR
from .costs import leg_cost_bps
from .data import WidePanel
from .sessions import session_table
from .weights import spec_for


def _sh(r: pd.Series) -> float:
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(PERIODS_PER_YEAR)) if sd > 0 and len(r) > 2 else 0.0


def decomposition(wide: WidePanel, symbols: list[str] | None = None) -> dict:
    """Overnight vs intraday bruts (fenêtres de séance locales) + coût aller-retour."""
    out = {}
    cost_bps = leg_cost_bps(wide.spread_bps)
    for s in (symbols or (INDEX14 + ["XAUUSD"])):
        if s not in wide.symbols:
            continue
        t = session_table(wide, s, spec_for(s))
        if len(t) < 30:
            continue
        t = t.copy()
        t["intra"] = t["close"] / t["open"] - 1.0
        t["on"] = t["open"] / t["close"].shift(1) - 1.0
        on = t["on"].dropna()
        intr = t["intra"].dropna()
        sp = float(wide.spread_bps.get(s, np.nan))
        leg = float(cost_bps.get(s, np.nan))
        out[s] = {
            "n_sessions": int(len(t)),
            "on_ann_pct": float(on.mean() * PERIODS_PER_YEAR * 100),
            "on_sharpe": _sh(on),
            "intra_ann_pct": float(intr.mean() * PERIODS_PER_YEAR * 100),
            "intra_sharpe": _sh(intr),
            "cc_ann_pct": float((t["close"] / t["close"].shift(1) - 1.0).mean() * PERIODS_PER_YEAR * 100),
            "spread_bps": sp,
            "leg_cost_bps": leg,
            "round_trip_ann_pct": float(2.0 * leg * PERIODS_PER_YEAR / 1e4 * 100),
            "autocorr_on": float(on.autocorr(1)),
            "corr_intra_next_on": float(t["intra"].corr(t["on"].shift(-1))),
        }
    return out


def gao_corr(wide: WidePanel, symbols: list[str] | None = None) -> dict:
    """Corrélation rendement 1re heure de séance -> dernière heure (proxy Gao 1h)."""
    out = {}
    for s in (symbols or INDEX14):
        if s not in wide.symbols:
            continue
        t = session_table(wide, s, spec_for(s))
        if len(t) < 30:
            continue
        # premier heure : open de la 1re barre -> close de la 1re barre ;
        # dernière heure : open de la dernière barre -> close de la dernière barre
        r1 = (wide.close_ff[s].reindex(t["start_ts"]).to_numpy() / t["open"].to_numpy() - 1.0)
        r2 = (t["close"].to_numpy() / wide.open_[s].reindex(t["last_ts"]).to_numpy() - 1.0)
        j = pd.DataFrame({"r1": r1, "r2": r2}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(j) < 30:
            continue
        out[s] = {
            "n": int(len(j)),
            "corr_first_last": float(j["r1"].corr(j["r2"])),
            "hit_sign": float(((j["r1"] > 0) == (j["r2"] > 0)).mean()),
            "mean_last_bps": float(j["r2"].mean() * 1e4),
        }
    return out


def hourly_momentum(wide: WidePanel, symbols: list[str] | None = None) -> dict:
    """corr(rendement passé k h, rendement 1 h suivant) sur FX majeurs."""
    out = {}
    for s in (symbols or ["EURUSD", "USDJPY", "GBPUSD", "AUDUSD"]):
        if s not in wide.symbols:
            continue
        r = wide.ret[s]
        row = {}
        for k in (1, 24, 120):
            past = (1.0 + r).rolling(k).apply(np.prod, raw=True).shift(1) - 1.0
            row[f"corr_k{k}"] = float(past.corr(r))
        row["autocorr_24h_anchor"] = float(
            wide.close_ff[s].resample("24h").last().pct_change().autocorr(1)
        )
        out[s] = row
    return out
