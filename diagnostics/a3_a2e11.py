"""A3 — décomposition de A2-E11 (4h, SR net 0,36) par instrument & par année + re-tests.

1. Rejoue A2-E11 (mêmes 9 folds, même config, seed 0) en capturant les scores par date d'échantillonnage
   et les poids complets (ffill) → vérifie la reproduction du Sharpe (≈ 0,36).
2. Décompose net = Σ_i (w_i·fwd_i − fees_i) par instrument (25) et par année.
3. Re-tests : (a) sans XAGUSD, (b) pondération inverse au spread, (c) EMA des scores + no-trade band.
4. Re-tests des baselines S0 sans XAGUSD.

Sorties : reports/diag/a3_a2e11.json + reports/diag/a2e11_paths.parquet (DEV seulement).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from approaches.a2_cgat.configs import TRIALS as A2_TRIALS  # noqa: E402
from approaches.a2_cgat.src.dataset import load_panel3d, weights_from_dense  # noqa: E402
from approaches.a2_cgat.src.evaluate import _std_y5, graph_for, load_closes  # noqa: E402
from approaches.a2_cgat.src.train import predict, train_model  # noqa: E402
from diagnostics.diag_common import ensure_out  # noqa: E402
from socle.config import BARS_PER_YEAR  # noqa: E402
from socle.costs import CostModel  # noqa: E402
from socle.engine import forward_returns, run_backtest  # noqa: E402
from socle.metrics import summarize  # noqa: E402
from socle.walkforward import purged_folds  # noqa: E402

TF = "4h"
TRIAL = "A2-E11"


def summarize_ret(ret: pd.Series, ppy: int, n_trials: int = 1) -> dict:
    return summarize(ret, None, ppy, n_trials=n_trials)


def run_a2e11() -> dict:
    panel = load_panel3d(TF)
    closes, spread = load_closes(TF)
    cfg = A2_TRIALS[TRIAL]
    stride = int(cfg["stride"])
    graph = graph_for(panel)
    folds = purged_folds(pd.DatetimeIndex(panel.dates), h=max(panel.horizons))
    scores_parts, idx_parts, hist_all, fold_metrics, mask_parts = [], [], [], [], []
    for k, fold in enumerate(folds):
        i_tr, i_va, i_te = fold.i_train[::stride], fold.i_valid[::stride], fold.i_test[::stride]
        Xtr, Y1tr, Y3tr, Y5tr = panel.X[i_tr], panel.Y1[i_tr], panel.Y3[i_tr], panel.Y5[i_tr]
        Xva, Y1va, Y3va, Y5va = panel.X[i_va], panel.Y1[i_va], panel.Y3[i_va], panel.Y5[i_va]
        Xte = panel.X[i_te]
        keep = np.isfinite(Y1tr).any(axis=(1, 2))
        y5_tr, y5_va, _ = _std_y5(Y5tr[keep], Y5va, Y5va)
        y1_tr = np.clip(Y1tr[keep], -3.0, 3.0).astype(np.float32)
        y1_va = np.clip(Y1va, -3.0, 3.0).astype(np.float32)
        model, hist = train_model(
            Xtr[keep], y1_tr, Y3tr[keep], y5_tr, Xva, y1_va, Y3va, y5_va, graph["adj"], panel.horizons, cfg
        )
        pred = predict(model, Xte, graph["adj"])
        h_idx = panel.horizons.index(int(cfg["h_star"]))
        sc = pred["l1"][:, :, h_idx]
        scores_parts.append(sc)
        idx_parts.append(pd.DatetimeIndex(panel.dates[i_te]))
        m = panel.M[i_te]
        mask_parts.append(m)
        w = weights_from_dense(panel.dates[i_te], panel.symbols, sc, m)
        idx = pd.DatetimeIndex(panel.dates[fold.i_test])
        w_full = w.reindex(idx, method="ffill").fillna(0.0)[closes.columns]
        c = closes.reindex(idx)
        s = spread.reindex(idx)
        r1 = run_backtest(w_full, c, s, CostModel())
        m1 = summarize(r1.returns, r1.turnover, BARS_PER_YEAR[TF], n_trials=1)
        m1["fold"] = k
        fold_metrics.append(m1)
        hist_all.append(hist)
        print(f"fold {k} sharpe {m1['sharpe']:.3f}", flush=True)
    sidx = pd.DatetimeIndex(np.concatenate([i.values for i in idx_parts]))
    scores = pd.DataFrame(np.concatenate(scores_parts), index=sidx, columns=panel.symbols)
    mask = pd.DataFrame(np.concatenate(mask_parts), index=sidx, columns=panel.symbols)
    return {
        "panel": panel,
        "closes": closes,
        "spread": spread,
        "scores": scores,
        "mask": mask,
        "folds": folds,
        "fold_metrics": fold_metrics,
        "cfg": cfg,
    }


def weights_from_score_df(
    score_df: pd.DataFrame, mask_df: pd.DataFrame | None = None, spread_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """score (dates×symbols, NaN si absent) → poids dollar-neutres |w|₁=1. Optionnel: /spread."""
    S = score_df.copy()
    if spread_df is not None:
        sp = spread_df.reindex(index=S.index, columns=S.columns)
        S = S.div(sp.where(sp > 0))
    S = S.where(mask_df) if mask_df is not None else S
    mu = S.mean(axis=1)
    Z = S.sub(mu, axis=0)
    den = Z.abs().sum(axis=1)
    W = Z.div(den.replace(0, np.nan), axis=0).fillna(0.0)
    return W


def ffill_to(w: pd.DataFrame, target_index: pd.DatetimeIndex, closes: pd.DataFrame) -> pd.DataFrame:
    return w.reindex(target_index, method="ffill").fillna(0.0)[closes.columns]


def ev(name: str, w: pd.DataFrame, closes: pd.DataFrame, spread: pd.DataFrame, ppy: int) -> dict:
    r1 = run_backtest(w, closes, spread, CostModel())
    r2 = run_backtest(w, closes, spread, CostModel(mult=2.0))
    m = summarize(r1.returns, r1.turnover, ppy, n_trials=1)
    m["sharpe_x2"] = summarize(r2.returns, r2.turnover, ppy, n_trials=1)["sharpe"]
    m["gross_sharpe"] = summarize(r1.gross, None, ppy, n_trials=1)["sharpe"]
    m["vol_ann"] = float(r1.returns.std() * np.sqrt(ppy))
    m["fees_bps_bar"] = float(r1.fees.mean() * 1e4)
    m["name"] = name
    return m


def main() -> int:
    ensure_out()
    res = run_a2e11()
    panel, closes, spread, scores = res["panel"], res["closes"], res["spread"], res["scores"]
    ppy = BARS_PER_YEAR[TF]
    mask_df = res["mask"]
    # index complet = union des index de test de tous les folds (comme evaluate.run_walkforward)
    folds = res["folds"]
    full_idx = pd.DatetimeIndex(np.concatenate([panel.dates[f.i_test] for f in folds]))

    # --- poids de référence depuis les scores (identique à weights_from_dense)
    w_ref_s = weights_from_score_df(scores, mask_df)
    w_ref = ffill_to(w_ref_s, full_idx, closes)
    base = ev("A2-E11_ref", w_ref, closes.reindex(full_idx), spread.reindex(full_idx), ppy)
    print("ref:", {k: round(v, 3) if isinstance(v, float) else v for k, v in base.items()}, flush=True)

    # --- décomposition par instrument
    c = closes.reindex(full_idx)
    s = spread.reindex(full_idx)
    w = w_ref.where(c.notna(), 0.0)
    fwd = forward_returns(c).where(c.notna(), 0.0).fillna(0.0)
    gross_i = (w * fwd).sum(axis=0)
    dw = w.diff()
    if len(dw) > 0:
        dw.iloc[0] = w.iloc[0]
    spf = s.reindex(index=w.index, columns=w.columns).fillna(0.0)
    fee_i = dw.abs().mul(0.5 * spf + 0.5).sum(axis=0) / 1e4
    net_i = gross_i - fee_i
    contrib = pd.DataFrame({"gross": gross_i, "fees": fee_i, "net": net_i})
    contrib["net_bps"] = contrib["net"] * 1e4
    contrib["avg_abs_w"] = w.abs().mean(axis=0)
    contrib["share_abs_w"] = w.abs().sum(axis=0) / w.abs().sum().sum()
    # Sharpe de la contribution nette par actif
    net_series_i = (w * fwd) - dw.abs().mul(0.5 * spf + 0.5) / 1e4
    contrib["sharpe_contrib"] = net_series_i.mean() / net_series_i.std() * np.sqrt(ppy)
    contrib = contrib.sort_values("net_bps")
    per_asset = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in contrib.iterrows()}

    # --- par année
    ret = run_backtest(w_ref, closes.reindex(full_idx), spread.reindex(full_idx), CostModel()).returns
    yr = pd.DatetimeIndex(ret.index).year
    by_year = {}
    for y in sorted(set(yr)):
        r = ret[yr == y]
        by_year[int(y)] = {
            "n_bars": len(r),
            "total": float((1 + r).prod() - 1),
            "sharpe": float(r.mean() / r.std() * np.sqrt(ppy)) if r.std() > 0 else None,
        }

    # --- re-tests de base (a) sans XAGUSD
    retests = {}
    m_no_xag = mask_df.copy()
    m_no_xag["XAGUSD"] = False
    w_ax = weights_from_score_df(scores, m_no_xag)
    retests["sans_XAGUSD"] = ev("sans_XAGUSD", ffill_to(w_ax, full_idx, closes), c, s, ppy)

    # --- (b) inverse spread (sur les dates d'échantillonnage ; spread au moment du score)
    sp_s = spread.reindex(index=scores.index, columns=scores.columns)
    w_inv = weights_from_score_df(scores, mask_df, spread_df=sp_s)
    retests["inv_spread"] = ev("inv_spread", ffill_to(w_inv, full_idx, closes), c, s, ppy)

    # --- (c) EMA des scores + no-trade band
    ema_results = []
    for alpha in (1.0, 0.5, 0.25, 0.10):
        s_ema = scores.ewm(alpha=alpha, adjust=False).mean() if alpha < 1.0 else scores
        w_star = weights_from_score_df(s_ema, mask_df)
        for theta in (0.0, 0.02, 0.05, 0.10, 0.20):
            if theta == 0.0:
                w_path = w_star
            else:
                T = len(w_star)
                arr = w_star.to_numpy()
                cur = arr[0].copy()
                out = np.empty_like(arr)
                out[0] = cur
                for t in range(1, T):
                    tgt = arr[t]
                    delta = tgt - cur
                    need = np.abs(delta) > theta
                    cur = np.where(need, tgt, cur)
                    ss = np.abs(cur).sum()
                    if ss > 0:
                        cur = cur / ss
                    out[t] = cur
                w_path = pd.DataFrame(out, index=w_star.index, columns=w_star.columns)
            m = ev(f"ema{alpha}_band{theta}", ffill_to(w_path, full_idx, closes), c, s, ppy)
            ema_results.append(
                {
                    "alpha": alpha,
                    "theta": theta,
                    "sharpe": m["sharpe"],
                    "gross_sharpe": m["gross_sharpe"],
                    "sharpe_x2": m["sharpe_x2"],
                    "turnover": m["turnover"],
                    "turnover_day": float(m["turnover"] * (24 / 4) / 12) if False else None,
                    "fees_bps_bar": m["fees_bps_bar"],
                    "t_stat": m["t_stat"],
                }
            )
            print(f"ema alpha={alpha} theta={theta} sharpe={m['sharpe']:.3f} turn={m['turnover']:.3f}", flush=True)
    retests["ema_band"] = ema_results

    # --- baselines S0 sans XAGUSD
    from tools.run_baselines import (  # type: ignore  # noqa: PLC0415
        _to_hourly,
        daily_last_timestamps,
        equal_weight,
        random_daily_weights,
        tsmom_daily_weights,
    )

    closes_re = closes.copy()
    spread_re = spread.copy()
    c_no = closes_re.drop(columns=["XAGUSD"])
    s_no = spread_re.drop(columns=["XAGUSD"])
    dts = daily_last_timestamps(c_no)
    cd = c_no.loc[dts]
    s0 = {}

    def _ev0(name, wdf):
        r1 = run_backtest(wdf, c_no, s_no, CostModel())
        m = summarize(r1.returns, r1.turnover, ppy, n_trials=1)
        m["gross_sharpe"] = summarize(r1.gross, None, ppy, n_trials=1)["sharpe"]
        m["name"] = name
        return m

    for k in (5, 20):
        s0[f"tsmom_{k}j"] = _ev0(f"tsmom_{k}j", _to_hourly(tsmom_daily_weights(cd, k), c_no))
    s0["random_weights"] = _ev0("random_weights", _to_hourly(random_daily_weights(cd), c_no))
    s0["equal_weight_long"] = _ev0("equal_weight_long", equal_weight(c_no))
    for k, v in s0.items():
        print("S0 sans XAG", k, round(v["sharpe"], 3), round(v["gross_sharpe"], 3), flush=True)

    out = {
        "trial": TRIAL,
        "tf": TF,
        "repro_base": base,
        "fold_sharpes": [round(m["sharpe"], 4) for m in res["fold_metrics"]],
        "per_asset": per_asset,
        "by_year": by_year,
        "retests": retests,
        "s0_sans_xagusd": {
            k: {kk: float(vv) if isinstance(vv, (int, float, np.floating)) else vv for kk, vv in v.items()}
            for k, v in s0.items()
        },
    }
    (ROOT / "reports" / "diag" / "a3_a2e11.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    # chemins sauvegardés (DEV only)
    paths = pd.DataFrame({"date": w_ref.index})
    for col in w_ref.columns:
        paths[col] = w_ref[col].to_numpy()
    paths.to_parquet(ROOT / "reports" / "diag" / "a2e11_paths.parquet", index=False)
    print("wrote a3_a2e11.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
