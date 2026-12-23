"""Construction du portefeuille A4 deep (filtre -> sizing -> plafond -> vol cible -> cap DD).

Tout est causal : les poids du jour t n'utilisent que l'information <= t (probabilites
du modele entraine sur les fenetres precedentes, volatilite passee, P&L passe de la
strategie).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PortfolioCfg:
    # --- selection / sizing
    sizing: str = "lin"            # "lin" | "equal" | "pow"
    gamma: float = 1.0
    threshold: float = 0.55        # seuil absolu de probabilite (si quantile is None)
    quantile: float | None = None  # top-q cross-sectionnel du jour (prioritaire)
    # --- plafond de concentration
    cap: float | None = 0.10       # |w_i| max apres overlays (None = pas de plafond)
    # --- rythme de rebalancement
    rebal: int = 7                 # jours entre 2 rebalancements (1 = quotidien)
    # --- vol targeting
    vol_target: float | None = None   # vol annualisee cible (ex. 0.35) ; None = off
    vol_window: int = 60
    max_gross: float = 1.0         # exposition brute max (pas de levier si 1.0)
    # --- cap de drawdown (CPPI-like, applique aux dates de rebalancement)
    dd_start: float | None = None  # DD a partir duquel on reduit (ex. 0.10)
    dd_max: float | None = None    # DD auquel l'exposition tombe a dd_floor (ex. 0.25)
    dd_floor: float = 0.0
    # --- couts (pour la simulation interne du cap DD)
    cost_bps: float = 6.0


def select_rows(sig: pd.DataFrame, prob: pd.Series, cfg: PortfolioCfg) -> pd.DataFrame:
    """Lignes retenues (ts, symbol, side, prob, thr, raw) selon seuil absolu/quantile."""
    df = sig[["ts", "symbol", "side"]].copy()
    df["prob"] = pd.Series(prob.to_numpy(), index=sig.index) if not isinstance(prob, pd.Series) \
        else prob.reindex(sig.index)
    df = df[df["prob"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=["ts", "symbol", "side", "prob", "thr", "raw"])
    if cfg.quantile is not None:
        q = 1.0 - float(cfg.quantile)
        df["thr"] = df.groupby("ts")["prob"].transform(lambda x: x.quantile(q))
        keep = df["prob"] > df["thr"]
    else:
        df["thr"] = float(cfg.threshold)
        keep = df["prob"] > float(cfg.threshold)
    sel = df[keep].copy()
    if sel.empty:
        return pd.DataFrame(columns=["ts", "symbol", "side", "prob", "thr", "raw"])
    edge = (sel["prob"] - sel["thr"]).clip(lower=0.0)
    if cfg.sizing == "equal":
        size = pd.Series(1.0, index=sel.index)
    elif cfg.sizing == "pow":
        size = edge.pow(float(cfg.gamma))
    else:  # "lin"
        size = edge
    sel["raw"] = sel["side"].to_numpy() * size.to_numpy()
    return sel.reset_index(drop=True)


def base_weights(sig: pd.DataFrame, prob: pd.Series, dates: pd.DatetimeIndex,
                 symbols, cfg: PortfolioCfg) -> pd.DataFrame:
    """Poids de base : |w|=1 sur les noms selectionnes puis plafond (scale global)."""
    sel = select_rows(sig, prob, cfg)
    w = pd.DataFrame(0.0, index=dates, columns=list(symbols))
    if sel.empty:
        return w
    raw = sel.pivot_table(index="ts", columns="symbol", values="raw", aggfunc="sum")
    raw = raw.reindex(index=dates, columns=w.columns).fillna(0.0)
    den = raw.abs().sum(axis=1).replace(0.0, np.nan)
    w = raw.div(den, axis=0).fillna(0.0)
    if cfg.cap is not None:
        mx = w.abs().max(axis=1)
        scale = (float(cfg.cap) / mx.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
        w = w.mul(scale, axis=0)
    return w


def book_vol(weights: pd.DataFrame, rets: pd.DataFrame, window: int = 60) -> pd.Series:
    """Vol annualisee estimee du book : sqrt(w' Sigma_t w) * sqrt(365), Sigma sur 60 j <= t.

    Ne calcule que les lignes ou le book est non nul (dates de rebalancement selectionnees).
    """
    cols = list(weights.columns)
    out = pd.Series(np.nan, index=weights.index, dtype=float)
    r = rets.reindex(columns=cols).fillna(0.0)
    arr = r.to_numpy(dtype=float)
    nz = weights.abs().sum(axis=1).to_numpy() > 0.0
    wv = weights.to_numpy(dtype=float)
    for i in np.flatnonzero(nz):
        lo = max(0, i - int(window) + 1)
        R = arr[lo:i + 1]
        if R.shape[0] < 10:
            continue
        ww = wv[i]
        cov = np.cov(R.T, ddof=1)
        var = float(ww @ cov @ ww)
        out.iloc[i] = float(np.sqrt(max(var, 0.0) * 365.0))
    return out


def rebalance_schedule(dates: pd.DatetimeIndex, start_idx: int, rebal: int) -> pd.Series:
    """Masque booléen des dates de rebalancement (toutes les `rebal` dates des l'index start)."""
    n = len(dates)
    m = np.zeros(n, dtype=bool)
    if rebal <= 1:
        m[start_idx:] = True
    else:
        m[start_idx::int(rebal)] = True
    return pd.Series(m, index=dates)


def carry_forward(w_rebal: pd.DataFrame, rebal_mask: pd.Series) -> pd.DataFrame:
    """Poids tenus entre deux rebalancements : ffill depuis les dates de rebalancement."""
    w = w_rebal.where(rebal_mask, np.nan).ffill().fillna(0.0)
    return w


def build_weights(sig: pd.DataFrame, prob: pd.Series, dates: pd.DatetimeIndex,
                  symbols, closes: pd.DataFrame, funding: pd.DataFrame | None,
                  cfg: PortfolioCfg, start_idx: int) -> tuple[pd.DataFrame, dict]:
    """Poids finaux (avec vol targeting et cap de drawdown) + diagnostic.

    Etapes :
      1. selection/sizing/plafond sur chaque date -> w_base (toutes dates, 0 hors selection)
      2. ne garder que les dates de rebalancement (toutes les `rebal` dates depuis start_idx)
      3. vol targeting : scale = min(max_gross, vol_target / vol_book) applique a la date de rebalancement
      4. tenue entre rebalancements (ffill)
      5. cap de drawdown sequentiel (n'utilise que le P&L passe de la strategie)
    """
    wb = base_weights(sig, prob, dates, symbols, cfg)
    mask = rebalance_schedule(dates, start_idx, cfg.rebal)
    w_reb = wb.where(mask, 0.0)

    diag: dict = {"rebal_dates": int(mask.sum())}
    if cfg.vol_target is not None:
        rets = closes.pct_change()
        bvol = book_vol(w_reb, rets, window=cfg.vol_window)
        scale = (float(cfg.vol_target) / bvol.replace(0.0, np.nan))
        scale = scale.clip(upper=float(cfg.max_gross)).fillna(0.0)
        # pas de levier au-dela de max_gross ; scale=0 si vol non estimable
        w_scaled = w_reb.mul(scale, axis=0)
        diag["vol_scale_mean"] = float(scale[mask].replace(0, np.nan).mean())
        diag["vol_scale_min"] = float(scale[mask].min())
        diag["vol_scale_max"] = float(scale[mask].max())
        diag["book_vol_mean"] = float(bvol[mask].mean())
    else:
        w_scaled = w_reb
    w = carry_forward(w_scaled, mask)

    if cfg.dd_start is not None and cfg.dd_max is not None:
        w = apply_dd_cap(w, mask, closes, funding, cfg, start_idx, diag)

    return w, diag


def _net_return(w_row: pd.Series, prev_row: pd.Series, ret_fwd_row: pd.Series,
                fund_row: pd.Series | None, cost_bps: float) -> float:
    gross = float((w_row * ret_fwd_row).sum())
    turn = float((w_row - prev_row).abs().sum())
    fee = turn * cost_bps / 10_000.0
    f = float((w_row * fund_row).sum()) if fund_row is not None else 0.0
    return gross - fee - f


def dd_multiplier(dd: float, cfg: PortfolioCfg) -> float:
    """Multiplicateur d'exposition selon le drawdown courant (CPPI-like)."""
    if cfg.dd_start is None or cfg.dd_max is None:
        return 1.0
    if dd <= cfg.dd_start:
        return 1.0
    if dd >= cfg.dd_max:
        return float(cfg.dd_floor)
    frac = (cfg.dd_max - dd) / max(cfg.dd_max - cfg.dd_start, 1e-12)
    return float(cfg.dd_floor + (1.0 - cfg.dd_floor) * frac)


def simulate_equity(w: pd.DataFrame, closes: pd.DataFrame, funding: pd.DataFrame | None,
                    cost_bps: float, start_idx: int) -> np.ndarray:
    """Equity (base 1.0) jour par jour de start_idx a la fin, nette couts + funding."""
    ret_fwd = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fund = funding.reindex(index=closes.index, columns=closes.columns).fillna(0.0) \
        if funding is not None else None
    R = ret_fwd.to_numpy(dtype=float)
    W = w.to_numpy(dtype=float)
    F = fund.to_numpy(dtype=float) if fund is not None else None
    eq = np.ones(len(closes))
    e = 1.0
    for i in range(start_idx, len(closes)):
        prev = W[i - 1] if i > start_idx else np.zeros(W.shape[1])
        g = float(np.dot(W[i], R[i]))
        fee = float(np.abs(W[i] - prev).sum()) * cost_bps / 10_000.0
        fnd = float(np.dot(W[i], F[i])) if F is not None else 0.0
        e = e * (1.0 + g - fee - fnd)
        eq[i] = e
    return eq


def apply_dd_cap(w_target: pd.DataFrame, rebal_mask: pd.Series, closes: pd.DataFrame,
                 funding: pd.DataFrame | None, cfg: PortfolioCfg, start_idx: int,
                 diag: dict | None = None) -> pd.DataFrame:
    """Reduit l'exposition quand le DD courant depasse dd_start (mise a jour aux rebalancements)."""
    ret_fwd = closes.pct_change().shift(-1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fund = funding.reindex(index=closes.index, columns=closes.columns).fillna(0.0) \
        if funding is not None else None
    R = ret_fwd.to_numpy(dtype=float)
    W_t = w_target.to_numpy(dtype=float)
    F = fund.to_numpy(dtype=float) if fund is not None else None
    n, k = W_t.shape
    W = np.zeros_like(W_t)
    eq = 1.0
    peak = 1.0
    mult = 1.0
    mults = []
    for i in range(start_idx, n):
        if bool(rebal_mask.iloc[i]):
            dd = 1.0 - eq / peak
            mult = dd_multiplier(dd, cfg)
            mults.append(mult)
        W[i] = mult * W_t[i]
        prev = W[i - 1] if i > start_idx else np.zeros(k)
        g = float(np.dot(W[i], R[i]))
        fee = float(np.abs(W[i] - prev).sum()) * float(cfg.cost_bps) / 10_000.0
        fnd = float(np.dot(W[i], F[i])) if F is not None else 0.0
        eq = eq * (1.0 + g - fee - fnd)
        peak = max(peak, eq)
    out = pd.DataFrame(W, index=w_target.index, columns=w_target.columns)
    if diag is not None and mults:
        diag["dd_mult_mean"] = float(np.mean(mults))
        diag["dd_mult_min"] = float(np.min(mults))
        diag["dd_mult_frac_lt1"] = float(np.mean(np.asarray(mults) < 1.0))
    return out


def trim_leverage(w: pd.DataFrame, max_gross: float) -> pd.DataFrame:
    """Securite : si sum|w| > max_gross sur une ligne, rescale la ligne."""
    gross = w.abs().sum(axis=1)
    scale = (float(max_gross) / gross.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
    return w.mul(scale, axis=0)
