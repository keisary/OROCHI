"""Construction du jeu de donnees A4 deep (panel dev <= 2026-05-31, features v2, labels)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES, FEATURES_V2, signal_frame
from .labels import barrier_sigma, labels_frame, sign_labels
from .panel import (
    DEFAULT_STORE, DEV_END, eligibility, exclude_last_bar, load_panel, pivot, truncate_dev,
)

HORIZON = 14
K_BARRIER = 1.5
LOOKBACK_SIGNAL = 30


def build_dataset(store_root: str = DEFAULT_STORE, features: list[str] | None = None,
                  horizon: int = HORIZON, k: float = K_BARRIER,
                  label_kind: str = "tb", dev_end: str = DEV_END,
                  lookback_signal: int = LOOKBACK_SIGNAL) -> dict:
    """Charge le panel dev, construit les pivots, les signaux/features et les labels.

    label_kind : "tb" (triple-barriere H, k) ou "sign" (signe du rendement a H).
    Retourne un dict (dates, closes, highs, lows, funding, elig, sig, horizon, k).
    """
    feats = list(FEATURES_V2 if features is None else features)
    panel = load_panel(store_root)
    panel, _ = exclude_last_bar(panel)
    panel = truncate_dev(panel, dev_end)
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(panel["ts"], utc=True).unique()))
    if dates[-1] > pd.Timestamp(dev_end, tz="UTC"):
        raise SystemExit(f"fuite hold-out : derniere date {dates[-1]}")
    closes = pivot(panel, "close")
    highs = pivot(panel, "high")
    lows = pivot(panel, "low")
    qv = pivot(panel, "quote_volume")
    tbq = pivot(panel, "taker_buy_quote")
    funding = pivot(panel, "funding", agg="sum") if "funding" in panel.columns else None
    elig = eligibility(panel)

    sig = signal_frame(closes, qv, tbq, funding, elig, lookback_signal=lookback_signal,
                       high=highs, low=lows, features=feats)
    sig["date_idx"] = sig["date_idx"].astype(int)
    side_wide = pd.DataFrame(np.sign((closes / closes.shift(lookback_signal) - 1.0).to_numpy()),
                             index=closes.index, columns=closes.columns).fillna(0.0)
    if label_kind == "sign":
        lab = sign_labels(closes, side_wide, horizon=horizon)
    else:
        sigma = barrier_sigma(closes.pct_change(), window=20, horizon=horizon)
        lab = labels_frame(closes, highs, lows, side_wide, sigma, horizon=horizon, k=k)
    mi = pd.MultiIndex.from_arrays([sig["ts"], sig["symbol"]])
    sig["label"] = lab.stack().reindex(mi).to_numpy()
    return {
        "dates": dates, "closes": closes, "highs": highs, "lows": lows,
        "funding": funding, "elig": elig, "sig": sig,
        "horizon": int(horizon), "k": float(k), "label_kind": label_kind,
        "features": feats, "n": len(dates),
    }
