"""A4 ST-CGAT — entraînement & évaluation walk-forward purgée (DEV uniquement, ensemble 5 seeds)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a2_cgat.src.graph import build_graph  # noqa: E402
from approaches.a4_st_cgat.dataset import HZ, load_cache  # noqa: E402
from approaches.a4_st_cgat.model import STCGAT  # noqa: E402
from socle.config import BARS_PER_YEAR  # noqa: E402
from socle.costs import CostModel  # noqa: E402
from socle.engine import run_backtest  # noqa: E402
from socle.metrics import summarize  # noqa: E402
from socle.walkforward import purged_folds  # noqa: E402

TF = "4h"


# --------------------------------------------------------------------------- utils
def prep_windows(Xpad: np.ndarray, idx: np.ndarray, T: int) -> np.ndarray:
    """(Dn+T-1, N, F) paddé → fenêtres causales (len(idx), N, T, F)."""
    w = sliding_window_view(Xpad, T, axis=0)  # (Dn, N, F, T)
    out = w[idx]  # (B, N, F, T)
    return np.ascontiguousarray(out.transpose(0, 1, 3, 2))


def pool_ic(scores: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(y)
    if m.sum() < 50:
        return float("nan")
    s = scores - np.nanmean(np.where(mask, scores, np.nan), axis=1, keepdims=True)
    a = s[m]
    b = y[m]
    r = spearmanr(a, b).statistic
    return float(r)


def ic_loss(scores: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask & torch.isfinite(y)
    cnt = mask.sum(1, keepdim=True).clamp(min=1.0)
    s = scores - (scores * mask).sum(1, keepdim=True) / cnt
    a = s[m]
    b = torch.nan_to_num(y[m])
    a = a - a.mean()
    b = b - b.mean()
    den = a.pow(2).sum().sqrt() * b.pow(2).sum().sqrt() + 1e-8
    return -(a * b).sum() / den


def utility_loss(
    scores: torch.Tensor,
    spread: torch.Tensor,
    fwd: torch.Tensor,
    mask: torch.Tensor,
    inv_spread: bool,
    ppy: float,
    slip_bp: float = 0.5,
) -> torch.Tensor:
    s = torch.where(spread > 0, scores / spread.clamp(min=1e-6), scores) if inv_spread else scores
    cnt = mask.sum(1, keepdim=True).clamp(min=1.0)
    w = s - (s * mask).sum(1, keepdim=True) / cnt
    w = w * mask.float()
    den = w.abs().sum(1, keepdim=True)
    w = w / den.clamp(min=1e-8)
    fw = torch.nan_to_num(fwd, nan=0.0) * mask.float()
    gross = (w * fw).sum(1)
    c = (0.5 * torch.nan_to_num(spread, nan=0.0) + slip_bp) / 1e4
    w_prev = torch.cat([torch.zeros_like(w[:1]), w[:-1]], dim=0)
    fees = ((w - w_prev).abs() * c).sum(1)
    net = gross - fees
    sh = net.mean() / (net.std(unbiased=False) + 1e-8) * math.sqrt(ppy)
    return -sh


def weights_from_scores(
    scores: np.ndarray, spread: np.ndarray, mask: np.ndarray, inv_spread: bool, vol_scale: np.ndarray | None = None
) -> np.ndarray:
    s = scores.astype(np.float64).copy()
    if inv_spread:
        s = s / np.where(spread > 0, spread, np.nan)
    if vol_scale is not None:
        vs = np.where(np.isfinite(vol_scale) & (vol_scale > 0), vol_scale, np.nan)
        s = s / vs
    s = np.where(mask, s, np.nan)
    mu = np.nanmean(s, axis=1, keepdims=True)
    z = s - mu
    den = np.nansum(np.abs(z), axis=1, keepdims=True)
    w = np.where(den > 0, z / np.where(den > 0, den, 1.0), 0.0)
    return np.nan_to_num(w, nan=0.0)


def zscore_R(Rtr: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(Rtr, axis=0)
    sd = np.nanstd(Rtr, axis=0)
    sd = np.where(sd > 0, sd, 1.0)

    def f(a):
        return np.clip(np.nan_to_num((a - mu) / sd, nan=0.0), -5.0, 5.0).astype(np.float32)

    return f(Rtr), f(R)


# --------------------------------------------------------------------------- train one seed
def train_seed(
    cfg, Xtr, Rtr, Mtr, ytr, fwdtr, sprtr, Xva, Rva, Mva, yva, adj, ppy, seed, device, base_idx=None, quote_idx=None
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = int(cfg["d"])
    factor = bool(cfg.get("arch", "stcgat") == "curl")
    model = STCGAT(
        n_feat=int(Xtr.shape[-1]),
        n_reg=int(Rtr.shape[1]),
        n_inst=int(Xtr.shape[1]),
        n_nodes=int(adj.shape[0]),
        d=d,
        heads=int(cfg["heads"]),
        layers=int(cfg["layers"]),
        k=int(cfg.get("k", 3)),
        dropout=float(cfg["dropout"]),
        use_film=bool(cfg.get("film", True)),
        factor=factor,
        base_idx=base_idx,
        quote_idx=quote_idx,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))

    Xtr_t = torch.from_numpy(Xtr).to(device)
    Rtr_t = torch.from_numpy(Rtr).to(device)
    Mtr_t = torch.from_numpy(Mtr).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    fwd_t = torch.from_numpy(fwdtr).to(device)
    spr_t = torch.from_numpy(sprtr).to(device)
    Xva_t = torch.from_numpy(Xva).to(device)
    Rva_t = torch.from_numpy(Rva).to(device)

    best = {"ic": -np.inf, "state": None, "epoch": -1}
    hist = []
    for ep in range(int(cfg["max_epochs"])):
        model.train()
        s = model(Xtr_t, Rtr_t, adj)
        if cfg["loss"] == "ic":
            loss = ic_loss(s, ytr_t, Mtr_t)
        else:
            loss = utility_loss(s, spr_t, fwd_t, Mtr_t, bool(cfg.get("inv_spread", True)), ppy)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            sv = model(Xva_t, Rva_t, adj).cpu().numpy()
        vic = pool_ic(sv, yva, Mva)
        hist.append({"epoch": ep, "loss": float(loss.item()), "val_ic": float(vic)})
        if np.isfinite(vic) and vic > best["ic"]:
            best = {
                "ic": float(vic),
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "epoch": ep,
            }
        elif ep - best["epoch"] >= int(cfg["patience"]):
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return model, hist, best


@torch.no_grad()
def predict(model, X, R, adj, device, batch=256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i : i + batch]).to(device)
        rb = torch.from_numpy(R[i : i + batch]).to(device)
        out.append(model(xb, rb, adj).cpu().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- experiment
def run_experiment(name: str, cfg: dict, ds: dict | None = None, save: bool = True) -> dict:
    t0 = time.time()
    ds = ds if ds is not None else load_cache()
    dates = ds["dates"]
    symbols = [str(s) for s in ds["symbols"]]
    N = len(symbols)
    T = int(cfg["T"])
    F = len(ds["feat_names"]) + len(ds["exog_names"])
    Xall = np.concatenate([ds["X"], ds["E"]], axis=-1).astype(np.float32)
    Xpad = np.concatenate([np.zeros((T - 1, N, F), dtype=np.float32), Xall], axis=0)
    R = np.nan_to_num(ds["R"], nan=0.0).astype(np.float32)
    mask_all = ds["present"].copy()
    if cfg.get("drop_xag", False):
        mask_all[:, symbols.index("XAGUSD")] = False
    close = ds["close"]
    spread = ds["spread"]
    h = int(cfg["h"])
    Y = ds[f"y_{h}"].astype(np.float32)
    FWD = ds[f"fwd_{h}"].astype(np.float32)
    ppy = float(BARS_PER_YEAR[TF]) / h
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(8)
    _g = build_graph(symbols, self_loops=True)
    adj = torch.from_numpy(_g["adj"]).to(device)
    base_idx = (_g["base"] - _g["n_inst"]).astype(np.int64)
    quote_idx = (_g["quote"] - _g["n_inst"]).astype(np.int64)
    folds = purged_folds(pd.DatetimeIndex(dates), h=max(HZ))
    if cfg.get("max_folds"):
        folds = folds[: int(cfg["max_folds"])]
    closes_df = pd.DataFrame(close, index=pd.DatetimeIndex(dates), columns=symbols)
    spreads_df = pd.DataFrame(spread, index=pd.DatetimeIndex(dates), columns=symbols)
    vol_scale = None
    if cfg.get("vol_scale", False):
        v = closes_df.pct_change(fill_method=None).rolling(24).std()
        med = v.median(axis=1)
        vol_scale = v.to_numpy(dtype=np.float64)
        vol_scale = np.where(np.isfinite(vol_scale) & (vol_scale > 0), vol_scale, np.nan)
        for i in range(len(vol_scale)):
            bad = ~np.isfinite(vol_scale[i])
            if bad.any():
                fill = med.iloc[i] if np.isfinite(med.iloc[i]) else 0.005
                vol_scale[i, bad] = fill

    seeds = list(range(int(cfg.get("seeds", 5))))
    all_ret, all_ret2, all_turn, all_gross, all_fees = [], [], [], [], []
    fold_metrics = []
    seed_rets = {s: [] for s in seeds}
    ic_parts, ic_parts_seed = [], {s: [] for s in seeds}
    for k, fold in enumerate(folds):
        tr = fold.i_train[fold.i_train <= fold.i_valid[0] - h - 2][::h]
        va = fold.i_valid[fold.i_valid <= fold.i_test[0] - h - 2][::h]
        te = fold.i_test[::h]
        Xtr = prep_windows(Xpad, tr, T)
        Xva = prep_windows(Xpad, va, T)
        Xte = prep_windows(Xpad, te, T)
        Rtr = zscore_R(R[tr], R[tr])[0]
        Rva = zscore_R(R[tr], R[va])[1]
        Rte = zscore_R(R[tr], R[te])[1]
        Mtr, Mva, Mte = mask_all[tr], mask_all[va], mask_all[te]
        ytr, yva, yte = Y[tr], Y[va], Y[te]
        fwtr, sprtr = FWD[tr], spread[tr]
        scores_seeds = []
        for s in seeds:
            model, _hist, _best = train_seed(
                cfg,
                Xtr,
                Rtr,
                Mtr,
                ytr,
                fwtr,
                sprtr,
                Xva,
                Rva,
                Mva,
                yva,
                adj,
                ppy,
                s,
                device,
                base_idx=base_idx,
                quote_idx=quote_idx,
            )
            ste = predict(model, Xte, Rte, adj, device)
            scores_seeds.append(ste)
            ic_parts_seed[s].append(pool_ic(ste, yte, Mte))
            # portefeuille du seed seul (pour la dispersion inter-seeds)
            w_s = weights_from_scores(
                ste, spread[te], Mte, bool(cfg.get("inv_spread", True)), None if vol_scale is None else vol_scale[te]
            )
            idx_f = pd.DatetimeIndex(dates[fold.i_test])
            wf_s = (
                pd.DataFrame(w_s, index=pd.DatetimeIndex(dates[te]), columns=symbols)
                .reindex(idx_f, method="ffill")
                .fillna(0.0)
            )
            r_s = run_backtest(wf_s, closes_df.reindex(idx_f), spreads_df.reindex(idx_f), CostModel()).returns
            seed_rets[s].append(r_s)
            del model
        torch.cuda.empty_cache()
        ens = np.mean(np.stack(scores_seeds, axis=0), axis=0)
        ic_parts.append(pool_ic(ens, yte, Mte))
        w_ens = weights_from_scores(
            ens, spread[te], Mte, bool(cfg.get("inv_spread", True)), None if vol_scale is None else vol_scale[te]
        )
        idx_f = pd.DatetimeIndex(dates[fold.i_test])
        w_full = (
            pd.DataFrame(w_ens, index=pd.DatetimeIndex(dates[te]), columns=symbols)
            .reindex(idx_f, method="ffill")
            .fillna(0.0)
        )
        c_f = closes_df.reindex(idx_f)
        s_f = spreads_df.reindex(idx_f)
        r1 = run_backtest(w_full, c_f, s_f, CostModel())
        r2 = run_backtest(w_full, c_f, s_f, CostModel(mult=2.0))
        m = summarize(r1.returns, r1.turnover, BARS_PER_YEAR[TF], n_trials=1)
        m["sharpe_x2"] = summarize(r2.returns, r2.turnover, BARS_PER_YEAR[TF], n_trials=1)["sharpe"]
        m["gross_sharpe"] = summarize(r1.gross, None, BARS_PER_YEAR[TF], n_trials=1)["sharpe"]
        m["fees_bps_bar"] = float(r1.fees.mean() * 1e4)
        m["fold"] = k
        fold_metrics.append(m)
        all_ret.append(r1.returns)
        all_ret2.append(r2.returns)
        all_turn.append(r1.turnover)
        all_gross.append(r1.gross)
        all_fees.append(r1.fees)
        print(f"[{name}] fold {k} ic={ic_parts[-1]:.4f} sharpe={m['sharpe']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    ret = pd.concat(all_ret).sort_index()
    ret2 = pd.concat(all_ret2).sort_index()
    turn = pd.concat(all_turn).sort_index()
    ppy_tf = BARS_PER_YEAR[TF]
    m = summarize(ret, turn, ppy_tf, n_trials=1)
    m["sharpe_x2"] = summarize(ret2, turn, ppy_tf, n_trials=1)["sharpe"]
    m["gross_sharpe"] = summarize(pd.concat(all_gross).sort_index(), None, ppy_tf, n_trials=1)["sharpe"]
    m["fees_bps_bar"] = float(pd.concat(all_fees).mean() * 1e4)
    m["vol_ann"] = float(ret.std() * np.sqrt(ppy_tf))
    seed_sharpes = []
    for s in seeds:
        rs = pd.concat(seed_rets[s]).sort_index()
        seed_sharpes.append(float(summarize(rs, None, ppy_tf, n_trials=1)["sharpe"]))
    out = {
        "exp": name,
        "cfg": cfg,
        "n_features": int(F),
        "n_params": None,
        "seconds": round(time.time() - t0, 1),
        "metrics": m,
        "ic_oos": float(np.nanmean(ic_parts)),
        "ic_by_fold": [float(x) for x in ic_parts],
        "fold_sharpes": [round(float(x["sharpe"]), 4) for x in fold_metrics],
        "folds_positive": int(sum(1 for x in fold_metrics if x["sharpe"] > 0)),
        "seed_sharpes": seed_sharpes,
        "seed_sharpe_mean": float(np.mean(seed_sharpes)),
        "seed_sharpe_std": float(np.std(seed_sharpes)),
        "turnover_per_day": float(m["turnover"] * 6.0),
    }
    if save:
        outdir = ROOT / "reports" / "a4_st"
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / f"{name}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(
        f"[{name}] DONE ic={out['ic_oos']:.4f} sharpe={m['sharpe']:.3f} gross={m['gross_sharpe']:.3f} "
        f"x2={m['sharpe_x2']:.3f} folds+={out['folds_positive']}/9 "
        f"seedmean={out['seed_sharpe_mean']:.3f}±{out['seed_sharpe_std']:.3f}",
        flush=True,
    )
    return out
