"""A4 — plancher ML tabulaire : Ridge, ElasticNet, LightGBM ciblant L1cs (plancher σ).

Même découpage que A1/A2 : `purged_folds(dates, h=max(horizons natifs))` (train 2 ans / valid 3 mois /
test 6 mois, 9 folds DEV). Pour chaque horizon étendu : purge supplémentaire h+2 barres entre phases,
sous-échantillonnage 1 date / h barres (stride = h).
Cible unique : L1cs (label cross-section, plancher σ q10 par symbole), clip ±3 pour l'apprentissage.
Évaluation : IC OOS (Spearman poolé sur les prédictions de test), portefeuille = score dé-moyenné
|w|₁=1 → backtest juge (coûts, ×2), avec et sans XAGUSD.

Horizons : 1h → [4, 24, 48, 120] barres (4h, 24h, 48h, 5 j) ; 4h → [1, 6, 12, 30] barres (= 4h…5 j).

Usage : PY_HERMES diagnostics/a4_ml_baselines.py   (sklearn + lightgbm, sans torch)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diagnostics.diag_common import SIGMA_W, ensure_out, load_features_dev, load_panel_dev  # noqa: E402
from socle.config import BARS_PER_YEAR  # noqa: E402
from socle.costs import CostModel  # noqa: E402
from socle.engine import run_backtest  # noqa: E402
from socle.metrics import summarize  # noqa: E402
from socle.walkforward import purged_folds  # noqa: E402

HZ = {"1h": [4, 24, 48, 120], "4h": [1, 6, 12, 30]}
NATIVE_H = {"1h": (1, 4, 8, 24), "4h": (1, 2, 6, 12)}


def build_l1cs(tf: str, hs: list[int]) -> pd.DataFrame:
    p = load_panel_dev(tf)
    w = SIGMA_W[tf]
    parts = []
    for _, g0 in p.groupby("symbol", sort=True):
        g = g0.sort_values("ts").reset_index(drop=True)
        c = g["close"].to_numpy(dtype=float)
        n = len(c)
        ret1 = np.full(n, np.nan)
        ret1[1:] = c[1:] / c[:-1] - 1.0
        sigma = pd.Series(ret1).rolling(w, min_periods=w).std(ddof=1).to_numpy()
        floor = np.nanquantile(sigma, 0.10)
        sig = np.maximum(sigma, floor)
        out = {"ts": g["ts"].to_numpy(), "symbol": g["symbol"].iloc[0]}
        for h in hs:
            fwd = np.full(n, np.nan)
            if h < n:
                fwd[: n - h] = c[h:] / c[: n - h] - 1.0
            out[f"l1_{h}"] = fwd / (sig * np.sqrt(h))
        parts.append(pd.DataFrame(out))
    df = pd.concat(parts, ignore_index=True)
    mi = pd.MultiIndex.from_frame(df[["ts", "symbol"]])
    for h in hs:
        wdf = df.pivot(index="ts", columns="symbol", values=f"l1_{h}")
        df[f"l1cs_{h}"] = wdf.sub(wdf.mean(axis=1), axis=0).stack().reindex(mi).to_numpy()
    return df.sort_values(["ts", "symbol"]).reset_index(drop=True)


def load_closes(tf: str):
    p = pd.read_parquet(ROOT / f"data/panels/fx_{tf}.parquet", columns=["ts", "symbol", "close", "spread_bps"])
    p = p[p["ts"] <= pd.Timestamp("2021-12-31 23:59:59", tz="UTC")].copy()
    p["ts"] = p["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    closes = p.pivot(index="ts", columns="symbol", values="close").sort_index()
    spread = p.pivot(index="ts", columns="symbol", values="spread_bps").sort_index()
    return closes, spread


def make_models():
    import lightgbm as lgb  # noqa: PLC0415
    from sklearn.linear_model import ElasticNet, Ridge  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    return {
        "ridge": lambda: Ridge(alpha=1.0),
        "enet": lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=1e-3, l1_ratio=0.5, max_iter=2000)),
        "lgbm": lambda: lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=8,
            random_state=0,
            verbose=-1,
        ),
    }


def weights_from_scores(
    te_dates: np.ndarray, symbols: list[str], pos: np.ndarray, sidx: np.ndarray, scores: np.ndarray
) -> pd.DataFrame:
    D, S = len(te_dates), len(symbols)
    M = np.full((D, S), np.nan)
    M[pos, sidx] = scores
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(M, axis=1, keepdims=True)
        Z = M - mu
        den = np.nansum(np.abs(Z), axis=1, keepdims=True)
    W = np.where(den > 0, Z / np.where(den > 0, den, 1.0), 0.0)
    W = np.nan_to_num(W, nan=0.0)
    return pd.DataFrame(W, index=pd.DatetimeIndex(te_dates), columns=symbols)


def eval_w(w: pd.DataFrame, full_idx: pd.DatetimeIndex, closes: pd.DataFrame, spread: pd.DataFrame, ppy: int) -> dict:
    c = closes.reindex(full_idx)
    s = spread.reindex(full_idx)
    wf = w.reindex(full_idx, method="ffill").fillna(0.0)[closes.columns]
    r1 = run_backtest(wf, c, s, CostModel())
    r2 = run_backtest(wf, c, s, CostModel(mult=2.0))
    m = summarize(r1.returns, r1.turnover, ppy, n_trials=1)
    m["sharpe_x2"] = summarize(r2.returns, r2.turnover, ppy, n_trials=1)["sharpe"]
    m["gross_sharpe"] = summarize(r1.gross, None, ppy, n_trials=1)["sharpe"]
    m["vol_ann"] = float(r1.returns.std() * np.sqrt(ppy))
    m["fees_bps_bar"] = float(r1.fees.mean() * 1e4)
    m["returns"] = r1.returns
    m["turnover_ser"] = r1.turnover
    return m


def main() -> int:
    ensure_out()
    out = {}
    for tf in ("1h", "4h"):
        t0 = time.time()
        meta, cols, X = load_features_dev(tf, normalize=True)
        hs = HZ[tf]
        lab = build_l1cs(tf, hs)
        assert (lab["ts"].to_numpy() == meta["ts"].to_numpy()).all() and (
            lab["symbol"].to_numpy() == meta["symbol"].to_numpy()
        ).all()
        Y = {h: lab[f"l1cs_{h}"].to_numpy(dtype=np.float64) for h in hs}
        dates = np.sort(meta["ts"].unique())
        dpos = np.searchsorted(dates, meta["ts"].to_numpy())
        symbols = sorted(meta["symbol"].unique().tolist())
        smap = {s: i for i, s in enumerate(symbols)}
        sidx = meta["symbol"].map(smap).to_numpy()
        folds = purged_folds(pd.DatetimeIndex(dates), h=max(NATIVE_H[tf]))
        closes, spread = load_closes(tf)
        ppy = BARS_PER_YEAR[tf]
        out[tf] = {}
        for h in hs:
            out[tf][str(h)] = {}
            y_all = Y[h]
            for fold_i, fold in enumerate(folds):
                tr = fold.i_train[fold.i_train <= fold.i_valid[0] - h - 2][::h]
                va = fold.i_valid[fold.i_valid <= fold.i_test[0] - h - 2][::h]
                te = fold.i_test[::h]
                mtr = np.isin(dpos, tr)
                mva = np.isin(dpos, va)
                mte = np.isin(dpos, te)
                ok_tr = mtr & np.isfinite(y_all) & np.isfinite(X).all(axis=1)
                ok_va = mva & np.isfinite(y_all) & np.isfinite(X).all(axis=1)
                ok_te = mte & np.isfinite(y_all)
                Xtr, ytr = X[ok_tr], np.clip(y_all[ok_tr], -3.0, 3.0)
                Xva, _yva = X[ok_va], np.clip(y_all[ok_va], -3.0, 3.0)
                Xte, yte = X[ok_te], y_all[ok_te]
                if fold_i == 0:
                    print(tf, "h", h, "fold0 sizes", Xtr.shape, Xva.shape, Xte.shape, flush=True)
                for name in ("ridge", "enet", "lgbm"):
                    mdl = make_models()[name]()
                    mdl.fit(Xtr, ytr)
                    pred = mdl.predict(Xte).astype(float)
                    ic = float(spearmanr(pred, yte).statistic) if len(yte) > 10 else float("nan")
                    # portefeuille : matrice (dates_te × 25)
                    te_dates_arr = dates[te]
                    dte = np.searchsorted(te, dpos[ok_te])
                    s_te = sidx[ok_te]
                    w = weights_from_scores(te_dates_arr, symbols, dte, s_te, pred)
                    full_idx = pd.DatetimeIndex(dates[fold.i_test])
                    m = eval_w(w, full_idx, closes, spread, ppy)
                    # sans XAGUSD
                    w_nx = w.copy()
                    w_nx["XAGUSD"] = np.nan
                    with np.errstate(invalid="ignore"):
                        Z = w_nx.sub(w_nx.mean(axis=1), axis=0)
                        den = Z.abs().sum(axis=1)
                        W = Z.div(den.replace(0, np.nan), axis=0).fillna(0.0)
                    m2 = eval_w(W, full_idx, closes, spread, ppy)
                    cell = out[tf][str(h)].setdefault(
                        name,
                        {
                            "ic": [],
                            "sharpe": [],
                            "gross": [],
                            "x2": [],
                            "no_xag": [],
                            "turn": [],
                            "fees": [],
                            "preds": [],
                            "ys": [],
                        },
                    )
                    cell["ic"].append(ic)
                    cell["sharpe"].append(float(m["sharpe"]))
                    cell["gross"].append(float(m["gross_sharpe"]))
                    cell["x2"].append(float(m["sharpe_x2"]))
                    cell["no_xag"].append(float(m2["sharpe"]))
                    cell["turn"].append(float(m["turnover"]))
                    cell["fees"].append(float(m["fees_bps_bar"]))
                    cell["preds"].append(pred)
                    cell["ys"].append(yte)
                print(f"  {tf} h={h} fold {fold_i} done ({time.time() - t0:.0f}s)", flush=True)
            # agrégation
            for name, cell in out[tf][str(h)].items():
                p = np.concatenate(cell["preds"])
                yv = np.concatenate(cell["ys"])
                ic_pool = float(spearmanr(p, yv).statistic)
                out[tf][str(h)][name] = {
                    "ic_pooled_oos": round(ic_pool, 4),
                    "ic_fold_mean": round(float(np.mean(cell["ic"])), 4),
                    "ic_fold_std": round(float(np.std(cell["ic"])), 4),
                    "fold_sharpes": [round(x, 3) for x in cell["sharpe"]],
                    "sharpe_mean_fold": round(float(np.mean(cell["sharpe"])), 3),
                    "sharpe_median_fold": round(float(np.median(cell["sharpe"])), 3),
                    "gross_mean_fold": round(float(np.mean(cell["gross"])), 3),
                    "x2_mean_fold": round(float(np.mean(cell["x2"])), 3),
                    "no_xag_mean_fold": round(float(np.mean(cell["no_xag"])), 3),
                    "turnover_mean_fold": round(float(np.mean(cell["turn"])), 4),
                    "fees_bps_bar_mean_fold": round(float(np.mean(cell["fees"])), 3),
                }
        out[tf]["_meta"] = {
            "folds": len(folds),
            "horizons": hs,
            "n_features": len(cols),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print("== done", tf, round(time.time() - t0, 1), "s", flush=True)

    (ROOT / "reports" / "diag" / "a4_ml_baselines.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote a4_ml_baselines.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
