"""DUKA1H — constructions de poids (toutes causales, grille horaire UTC).

Moteur à deux couches par barre h (timestamp T = début de barre) :
- Wg[i,h] : poids détenu sur le *gap* open(h)/close(h-1) (de la clôture précédente
  à l'ouverture de la barre) ;
- Wi[i,h] : poids détenu sur le corps de la barre close(h)/open(h).
Un poids « target » standard (détenu pendant toute la barre) a Wg = Wi = w.
Pour un overnight long : Wg = Wi = 1 sur les barres de la nuit, et sur la barre
d'ouverture de la séance suivante Wg = 1, Wi = 0 → sortie exacte à l'open.
Pour un short de gap week-end : Wg = -w, Wi = 0 sur la 1re barre du dimanche.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DAILY_ANCHOR_HOUR_UTC, SESSIONS
from .data import WidePanel, daily_close
from .sessions import SessionSpec, build_windows, session_table, weekend_first_bar_mask


def spec_for(symbol: str) -> SessionSpec:
    tz, h0, h1 = SESSIONS[symbol]
    return SessionSpec(tz, h0, h1)


def as_pair(w: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (w, w)


def normalize_signals(sig: pd.DataFrame, exposure: float = 1.0) -> pd.DataFrame:
    """w_i = exposure * s_i / Σ_j |s_j| parmi les actifs (0 si aucun)."""
    s = sig.fillna(0.0).astype(float)
    n = (s.abs() > 0).sum(axis=1)
    return s.div(n.where(n > 0), axis=0).fillna(0.0) * float(exposure)


def normalize_masks(mask: pd.DataFrame, exposure: float = 1.0) -> pd.DataFrame:
    m = mask.fillna(0.0).astype(float)
    tot = m.sum(axis=1)
    return m.div(tot.where(tot > 0), axis=0).fillna(0.0) * float(exposure)


def zeros_like(wide: WidePanel, cols) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=wide.ts, columns=list(cols))


# ---------------------------------------------------------------- baselines
def w_buyhold(wide: WidePanel, symbol: str, exposure: float = 1.0):
    w = pd.DataFrame(0.0, index=wide.ts, columns=[symbol])
    w.iloc[:, 0] = float(exposure)
    return as_pair(w)


def w_tsmom_daily(wide: WidePanel, symbols: list[str], lookback_anchors: int,
                  sign_mult: float = 1.0, exposure: float = 1.0,
                  dclose: pd.DataFrame | None = None):
    """TSMOM : signe du rendement sur k ancres (clôtures 22:00 UTC), poids quotidien."""
    dc = (daily_close(wide) if dclose is None else dclose)[symbols].ffill()
    score = dc.pct_change(int(lookback_anchors))
    sig = np.sign(score) * float(sign_mult)
    w_dates = normalize_signals(sig, exposure)
    return as_pair(daily_weights_to_grid(wide, w_dates))


def w_xsmom(wide: WidePanel, symbols: list[str], lookback_anchors: int,
            k_long: int, k_short: int, rebal: int = 5, exposure: float = 1.0,
            dclose: pd.DataFrame | None = None):
    """XSMOM : long top k_long / short bottom k_short, rebalancement toutes `rebal` dates.

    Poids = +1/k_long par nom long, -1/k_short par nom short (gross = 2 * exposure).
    """
    dc = (daily_close(wide) if dclose is None else dclose)[symbols].ffill()
    score = dc.pct_change(int(lookback_anchors))
    w_dates = pd.DataFrame(0.0, index=score.index, columns=symbols)
    last = pd.Series(0.0, index=symbols)
    for i in range(len(score)):
        s = score.iloc[i].dropna()
        s = s[np.isfinite(s.to_numpy())]
        if (i % int(rebal) == 0) and len(s) >= k_long + k_short:
            ranked = s.sort_values()
            w = pd.Series(0.0, index=symbols)
            w[ranked.index[-k_long:]] = 1.0 / k_long
            w[ranked.index[:k_short]] = -1.0 / k_short
            last = w
        w_dates.iloc[i] = last.to_numpy()
    return as_pair(daily_weights_to_grid(wide, w_dates * float(exposure)))


def daily_weights_to_grid(wide: WidePanel, w_dates: pd.DataFrame,
                          anchor_hour: int = DAILY_ANCHOR_HOUR_UTC) -> pd.DataFrame:
    """Poids quotidiens décidés à la clôture <= anchor_hour UTC, appliqués à partir de l'ancre."""
    if w_dates.empty:
        return pd.DataFrame(0.0, index=wide.ts, columns=w_dates.columns)
    idx = pd.DatetimeIndex(w_dates.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    anchors = idx + pd.Timedelta(hours=anchor_hour)
    pos = wide.ts.searchsorted(anchors)
    arr = np.full((len(wide.ts), w_dates.shape[1]), np.nan)
    vals = w_dates.fillna(0.0).to_numpy()
    for j, p in enumerate(pos):
        if p < len(wide.ts):
            arr[p] = vals[j]
    return pd.DataFrame(arr, index=wide.ts, columns=w_dates.columns).ffill().fillna(0.0)


# ---------------------------------------------------------------- H1 overnight
def overnight_masks(wide: WidePanel, symbols: list[str], cond: str | None = None,
                    trend: int | None = None) -> dict:
    on, exit_m, intrad, intra_gap = {}, {}, {}, {}
    for s in symbols:
        win = build_windows(wide, s, spec_for(s), cond=cond, trend=trend)
        on[s] = (win.overnight_mask & win.allow_overnight).astype(float)
        exit_m[s] = (win.exit_mask & win.allow_overnight).astype(float)
        intrad[s] = win.intraday_mask.astype(float)
        intra_gap[s] = win.intraday_gap_mask.astype(float)
    idx = wide.ts
    return {
        "on": pd.DataFrame(on, index=idx),
        "exit": pd.DataFrame(exit_m, index=idx),
        "intra": pd.DataFrame(intrad, index=idx),
        "intra_gap": pd.DataFrame(intra_gap, index=idx),
    }


def w_overnight(wide: WidePanel, symbols: list[str], exposure: float = 1.0,
                cond: str | None = None, trend: int | None = None):
    """Long overnight : entre à la clôture, sort à l'ouverture de la séance suivante."""
    m = overnight_masks(wide, symbols, cond=cond, trend=trend)
    wi = normalize_masks(m["on"], exposure)
    wg = normalize_masks(((m["on"] > 0) | (m["exit"] > 0)).astype(float), exposure)
    return (wg, wi)


def w_overnight_intraday(wide: WidePanel, symbols: list[str], exposure: float = 1.0):
    """Long overnight + short intraday (tug of war)."""
    m = overnight_masks(wide, symbols)
    on_i = normalize_masks(m["on"], exposure)
    on_g = normalize_masks(((m["on"] > 0) | (m["exit"] > 0)).astype(float), exposure)
    sh_i = normalize_masks(m["intra"], exposure)
    sh_g = normalize_masks(m["intra_gap"], exposure)
    return (on_g - sh_g, on_i - sh_i)


# ---------------------------------------------------------------- H2 intraday momentum
def w_gao(wide: WidePanel, symbols: list[str], exposure: float = 1.0,
          mode: str = "long_short"):
    """Gao et al. : signe du rendement de la 1re heure -> position dernière heure.

    Entrée à l'ouverture de la dernière barre de séance, sortie à sa clôture :
    Wg = 0, Wi = signal sur la barre h1.
    """
    if mode not in ("long_short", "long_only"):
        raise ValueError(mode)
    sig = zeros_like(wide, symbols)
    for s in symbols:
        t = session_table(wide, s, spec_for(s))
        if t.empty:
            continue
        first_idx = wide.ts.searchsorted(t["start_ts"].to_numpy())
        last_idx = wide.ts.searchsorted(t["last_ts"].to_numpy())
        o = wide.open_[s].to_numpy()[first_idx]
        c = wide.close_ff[s].to_numpy()[first_idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            r1 = c / o - 1.0
        ok = np.isfinite(r1)
        sgn = np.where(ok, np.sign(np.where(ok, r1, 0.0)), 0.0)
        if mode == "long_only":
            sgn = (sgn > 0).astype(float)
        arr = np.zeros(len(wide.ts))
        arr[last_idx] = sgn
        sig[s] = arr
    wi = normalize_signals(sig, exposure)
    return (zeros_like(wide, symbols), wi)


def w_session_momentum(wide: WidePanel, symbols: list[str], pre_hours: list[int],
                       hold_hours: list[int], exposure: float = 1.0):
    """Momentum de session FX : signe des heures `pre_hours` -> position `hold_hours`.

    Entrée à l'ouverture de la 1re heure de détention (Wg = 0 sur cette barre),
    détention jusqu'à la clôture de la dernière heure.
    """
    hrs = wide.ts.hour
    dates = pd.DatetimeIndex(wide.ts.date)
    pre_mask = np.isin(hrs, pre_hours)
    hold_mask = np.isin(hrs, hold_hours)
    first_hold = int(min(hold_hours))
    sig_i = zeros_like(wide, symbols)
    sig_g = zeros_like(wide, symbols)
    for s in symbols:
        r = wide.ret[s].to_numpy()
        df = pd.DataFrame({"lr": np.log1p(np.clip(r, -0.9, None)), "d": dates, "pre": pre_mask})
        g = df[df["pre"]].groupby("d")["lr"].agg(["sum", "count"])
        g = g[g["count"] == len(pre_hours)]
        sgn = pd.Series(np.sign(np.expm1(g["sum"].to_numpy())), index=pd.DatetimeIndex(g.index))
        s_at = sgn.reindex(dates).to_numpy()
        sig_i[s] = np.where(hold_mask, s_at, 0.0)
        sig_g[s] = np.where(hold_mask & (hrs != first_hold), s_at, 0.0)
    wi = normalize_signals(sig_i.fillna(0.0), exposure)
    wg = normalize_signals(sig_g.fillna(0.0), exposure)
    return (wg, wi)


# ---------------------------------------------------------------- H5 weekend
def w_weekend_short(wide: WidePanel, symbols: list[str], exposure: float = 1.0):
    """Short du gap week-end : Wg = -w sur la 1re barre du dimanche, Wi = 0 (sortie à l'open)."""
    m = pd.DataFrame({s: weekend_first_bar_mask(wide, s) for s in symbols}, index=wide.ts).astype(float)
    wg = -normalize_masks(m, exposure)
    return (wg, zeros_like(wide, symbols))
