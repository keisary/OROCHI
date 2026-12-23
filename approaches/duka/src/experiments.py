"""Exécution pré-enregistrée DUKA : construction des signaux/poids et évaluation des essais."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from socle.backtest.metrics import sharpe
from socle.backtest.walkforward import purged_splits

from .backtest import metrics_on, run_backtest
from .data import DataBundle, build_bundle, daily_returns
from .evaluate import check_thresholds, subperiod_metrics
from .portfolio import PortfolioConfig, build_weights
from .signals import (HORIZONS, MAIN_HORIZONS, apply_stop, demean_signal, ewma_vol,
                      horizon_returns, sign_score, xs_rank_score, zscore_score)


def signals_for(bundle: DataBundle, p: dict, rets_h: dict, sigma: pd.DataFrame) -> pd.DataFrame:
    score = p.get("score", "sign")
    hs = [int(h) for h in p.get("horizons", MAIN_HORIZONS)]
    if score == "z":
        sig = zscore_score(rets_h, sigma, hs)
    elif score == "xs_rank":
        sig = xs_rank_score(rets_h, bundle.eligible, horizon=hs[0],
                            quantile=float(p.get("quantile", 1.0 / 3.0)))
    else:
        sig = sign_score(rets_h, hs)
    if p.get("stop"):
        st = p["stop"]
        sig = apply_stop(sig, rets_h, horizon=int(st["horizon"]), threshold=float(st["threshold"]))
    if p.get("dollar_neutral"):
        sig = demean_signal(sig, bundle.eligible)
    return sig


def config_for(p: dict) -> PortfolioConfig:
    return PortfolioConfig(
        target_vol=float(p.get("target_vol", 0.10)),
        vol_span=int(p.get("vol_span", 63)),
        vol_min_periods=int(p.get("vol_min_periods", 42)),
        vol_floor=float(p.get("vol_floor", 0.04)),
        vol_cap=float(p.get("vol_cap", 0.80)),
        cov_window=int(p.get("cov_window", 63)),
        scale_mode=str(p.get("scale_mode", "cov")),
        k_const=float(p.get("k_const", 1.0)) if not isinstance(p.get("k_const"), str) else 1.0,
        w_cap=float(p.get("w_cap", 0.08)),
        gross_cap=float(p.get("gross_cap", 3.0)),
        band=float(p.get("band", 0.5)),
        band_nref=int(p.get("band_nref", 50)),
        rebalance_every=int(p.get("rebalance_every", 1)),
        hold_days=int(p.get("hold_days", 10)),
    )


def equal_weight_target(bundle: DataBundle, hold_days: int = 10) -> pd.DataFrame:
    e = bundle.eligible.astype(float)
    n = e.sum(axis=1).replace(0.0, np.nan)
    w = e.div(n, axis=0).fillna(0.0)
    target = w.where(bundle.valid).ffill(limit=int(hold_days)).fillna(0.0)
    return target.reindex(index=bundle.dates, columns=bundle.symbols).fillna(0.0)


class Builder:
    """Cache les bundles dérivés, signaux et poids par configuration."""

    def __init__(self, bundle: DataBundle):
        self.bundle = bundle
        self._bundles: dict[str, DataBundle] = {"all": bundle}
        self._state: dict[str, dict] = {}
        self.main_k_median: float | None = None
        self.main_params: dict | None = None

    # --- bundles dérivés (calendrier / sous-univers) ---
    def base_bundle(self, p: dict) -> DataBundle:
        if p.get("calendar") == "weekday":
            if "weekday" not in self._bundles:
                panel = self.bundle.panel
                ts = pd.to_datetime(panel["ts"], utc=True)
                sub = panel.loc[ts.dt.day_of_week < 5].reset_index(drop=True)
                self._bundles["weekday"] = build_bundle(sub)
            return self._bundles["weekday"]
        return self.bundle

    def effective_bundle(self, p: dict) -> DataBundle:
        b = self.base_bundle(p)
        filt = p.get("symbols_filter")
        if not filt:
            return b
        key = "filt:" + (p.get("calendar") or "all") + ":" + ",".join(sorted(filt))
        if key not in self._bundles:
            mask = pd.Series(False, index=b.symbols)
            mask[[s for s in filt if s in mask.index]] = True
            self._bundles[key] = replace(b, eligible=b.eligible & mask.to_numpy())
        return self._bundles[key]

    def state(self, b: DataBundle, key: str) -> dict:
        if key not in self._state:
            self._state[key] = {"bundle": b, "rets": daily_returns(b),
                                "rets_h": horizon_returns(b.close_ff, HORIZONS),
                                "sig_cache": {}, "w_cache": {}}
        return self._state[key]

    def _sig_key(self, p: dict) -> str:
        return repr((p.get("score", "sign"), tuple(p.get("horizons", MAIN_HORIZONS)),
                     repr(p.get("stop")), bool(p.get("dollar_neutral")),
                     p.get("quantile"), p.get("vol_span", 63), p.get("vol_min_periods", 42),
                     p.get("vol_floor", 0.04), p.get("vol_cap", 0.80)))

    def signals(self, p: dict) -> pd.DataFrame:
        b = self.effective_bundle(p)
        skey = "eff:" + (p.get("calendar") or "all") + ":" + ",".join(p.get("symbols_filter") or [])
        st = self.state(b, skey)
        key = self._sig_key(p)
        if key not in st["sig_cache"]:
            sigma = ewma_vol(st["rets"], span=int(p.get("vol_span", 63)),
                             min_periods=int(p.get("vol_min_periods", 42)),
                             floor=float(p.get("vol_floor", 0.04)),
                             cap=float(p.get("vol_cap", 0.80)))
            st["sig_cache"][key] = signals_for(b, p, st["rets_h"], sigma)
        return st["sig_cache"][key]

    def weights(self, p: dict) -> tuple[pd.DataFrame, dict]:
        b = self.effective_bundle(p)
        skey = "eff:" + (p.get("calendar") or "all") + ":" + ",".join(p.get("symbols_filter") or [])
        st = self.state(b, skey)
        key = repr(sorted((k, repr(v)) for k, v in p.items() if k != "grid"))
        if key in st["w_cache"]:
            return st["w_cache"][key]
        if p.get("protocol") == "equal_weight":
            w = equal_weight_target(b, hold_days=int(p.get("hold_days", 10)))
            diag = {"k": pd.Series(0.0, index=b.dates),
                    "avg_gross": float(w.abs().sum(axis=1).mean())}
            st["w_cache"][key] = (w, diag)
            return w, diag
        p2 = dict(p)
        if p2.get("k_const") == "median_of_main":
            if self.main_k_median is None:
                raise RuntimeError("k median de V1 non calcule")
            p2["k_const"] = self.main_k_median
        cfg = config_for(p2)
        sig = self.signals(p2)
        w, diag = build_weights(b, sig, cfg, rets=st["rets"])
        st["w_cache"][key] = (w, diag)
        return w, diag

    def ensure_main_k(self, main_params: dict) -> float:
        if self.main_k_median is None:
            b = self.effective_bundle(main_params)
            st = self.state(b, "eff:" + (main_params.get("calendar") or "all") + ":")
            cfg = config_for(main_params)
            sig = self.signals(main_params)
            from .portfolio import compute_scales
            sigma = ewma_vol(st["rets"], span=cfg.vol_span, min_periods=cfg.vol_min_periods,
                             floor=cfg.vol_floor, cap=cfg.vol_cap)
            raw = (sig.reindex(index=b.dates, columns=b.symbols).fillna(0.0)
                   / sigma).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            k = compute_scales(st["rets"], raw, b.eligible, cfg)
            act = k[k > 0]
            self.main_k_median = float(np.median(act)) if len(act) else 1.0
        return self.main_k_median


def nested_run(builder: Builder, p: dict, n_trials: int) -> dict:
    bundle = builder.bundle
    grid = p["grid"]
    train, test, embargo = int(p["train"]), int(p["test"]), int(p["embargo"])
    nets, nets_x2, weight_list = [], [], []
    for gp in grid:
        w, _ = builder.weights(gp)
        r1 = run_backtest(w, bundle, n_trials=1, mult=1.0)
        r2 = run_backtest(w, bundle, n_trials=1, mult=2.0)
        nets.append(r1.returns)
        nets_x2.append(r2.returns)
        weight_list.append(w)
    T = len(bundle.dates)
    net = pd.Series(0.0, index=bundle.dates)
    net_x2 = pd.Series(0.0, index=bundle.dates)
    w_out = pd.DataFrame(0.0, index=bundle.dates, columns=bundle.symbols)
    mask = np.zeros(T, dtype=bool)
    journal = []
    for fs, fe, ts, te in purged_splits(T, train, test, embargo):
        scores = [float(sharpe(n.iloc[fs:fe], periods=252)) for n in nets]
        pick = int(np.argmax(scores))
        net.iloc[ts:te] = nets[pick].iloc[ts:te].to_numpy()
        net_x2.iloc[ts:te] = nets_x2[pick].iloc[ts:te].to_numpy()
        w_out.iloc[ts:te] = weight_list[pick].iloc[ts:te].to_numpy()
        mask[ts:te] = True
        journal.append({
            "test_start": str(bundle.dates[ts].date()), "test_end": str(bundle.dates[te - 1].date()),
            "train_start": str(bundle.dates[fs].date()), "train_end": str(bundle.dates[fe - 1].date()),
            "pick": pick, "train_sharpe_pick": scores[pick],
            "params": {k: grid[pick].get(k) for k in ("score", "band", "rebalance_every")},
        })
    m1 = metrics_on(net, w_out, mask, n_trials=n_trials)
    m2 = metrics_on(net_x2, w_out, mask, n_trials=n_trials)
    m1["sharpe_x2"] = m2["sharpe"]
    m1["t_x2"] = m2["t_stat"]
    r1 = run_backtest(w_out, bundle, n_trials=n_trials, mult=1.0)
    sub = subperiod_metrics(net.where(mask), w_out, n_trials=n_trials)
    return {
        "metrics": m1, "subperiods": sub, "journal": journal,
        "returns": net.where(mask), "weights": w_out, "mask": mask,
        "gross": r1.gross, "fees": r1.fees, "bundle": bundle,
        "checks": check_thresholds(m1),
    }


def evaluate_entry(builder: Builder, entry: dict, n_trials: int) -> dict:
    p = dict(entry.get("params", {}))
    out = {
        "id": entry["id"], "role": entry.get("role", ""), "famille": entry.get("famille", ""),
        "params": {k: v for k, v in p.items() if k != "grid"},
    }
    if p.get("protocol") == "nested":
        out["params"]["grid_size"] = len(p["grid"])
        nres = nested_run(builder, p, n_trials)
        out.update({k: nres[k] for k in ("metrics", "subperiods", "journal", "checks", "bundle")})
        out["returns"] = nres["returns"]
        out["weights"] = nres["weights"]
        out["mask"] = nres["mask"]
        out["gross"] = nres["gross"]
        out["fees"] = nres["fees"]
        return out
    if entry["id"] == "DUKA-E09":
        builder.ensure_main_k(builder.main_params)
    b = builder.effective_bundle(p)
    w, diag = builder.weights(p)
    r1 = run_backtest(w, b, n_trials=n_trials, mult=1.0)
    r2 = run_backtest(w, b, n_trials=n_trials, mult=2.0)
    m = dict(r1.metrics)
    m["sharpe_x2"] = r2.metrics["sharpe"]
    m["t_x2"] = r2.metrics["t_stat"]
    window = np.ones(len(b.dates), dtype=bool)
    sub = subperiod_metrics(r1.returns, r1.weights, n_trials=n_trials)
    out.update({
        "metrics": m, "subperiods": sub, "checks": check_thresholds(m),
        "returns": r1.returns, "weights": r1.weights, "mask": window,
        "gross": r1.gross, "fees": r1.fees, "bundle": b,
        "diag": {"avg_gross": diag.get("avg_gross"), "avg_k": diag.get("avg_k"),
                 "median_k": diag.get("median_k_active"),
                 "max_abs_weight": diag.get("max_abs_weight"),
                 "n_active_mean": diag.get("n_active_mean"),
                 "n_dates": int(len(b.dates)),
                 "universe_n": int(b.static_keep.sum())},
    })
    return out
