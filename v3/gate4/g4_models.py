"""OROCHI v3 — PORTE 4.3 : modèles ultra-parcimonieux (M0 règle fixe, M1 Ridge/Logistic, M2 LightGBM, M3 GARCH).

Évaluation OOS walk-forward purgée 2018–2021 (train = toutes les années < y, purge exit_utc ≤ test_start−1h).
Features strictement causales : sig_z, sigma_t_bps, spread_entry_bps, vr5, pe4, hurst.
Sortie : reports/v3/gate4_models.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.common import V3_DATA, nw_tstat, save_json  # noqa: E402
from v3.event_studies.common import load_closes_ends  # noqa: E402

TEST_YEARS = [2018, 2019, 2020, 2021]
FEATS = ["sig_z", "sigma_t_bps", "spread_entry_bps", "vr5", "pe4", "hurst"]
MODEL_CANDS = ["spill_eurusd_0916", "eur_asym_comb", "chf_pre2h", "eur_post4h", "cad_tom_post4h"]
DAILY_SYM = {
    "spill_eurusd_0916": "EURUSD",
    "eur_asym_comb": "EURUSD",
    "chf_pre2h": "USDCHF",
    "eur_post4h": "EURUSD",
    "cad_tom_post4h": "USDCAD",
}


def maxdd(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    eq = np.cumsum(x)
    return float((eq - np.maximum.accumulate(eq)).min())


def eval_trades(n_total: int, g: np.ndarray, c: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    g = np.asarray(g, float)
    c = np.asarray(c, float)
    ok = np.isfinite(g) & np.isfinite(c)
    g, c, dates = g[ok], c[ok], pd.DatetimeIndex(dates)[ok]
    if len(g) == 0:
        return {"n_trades": 0}
    net = g - c
    net2 = g - 2 * c
    yrs = dates.year.to_numpy()
    ypos = {}
    for y in TEST_YEARS:
        m = yrs == y
        if m.sum() > 0:
            ypos[int(y)] = round(float(net[m].mean()), 2)
    evpy = len(net) / max(1, len(ypos))
    sharpe = float(net.mean() / net.std() * np.sqrt(evpy)) if len(net) > 10 and net.std() > 0 else float("nan")
    return {
        "n_trades": len(net),
        "coverage": round(float(len(net) / max(n_total, 1)), 3),
        "gross_bps": round(float(g.mean()), 3),
        "cost_bps": round(float(c.mean()), 3),
        "net_bps_trade": round(float(net.mean()), 3),
        "net_total_bps": round(float(net.sum()), 1),
        "net_stress2_bps": round(float(net2.mean()), 3),
        "t_net": round(float(nw_tstat(net, 1)), 2),
        "sharpe_ann": round(sharpe, 2) if np.isfinite(sharpe) else None,
        "maxdd_bps": round(maxdd(net), 1),
        "years_net_bps": ypos,
        "n_pos_years": sum(1 for v in ypos.values() if v > 0),
        "n_years": len(ypos),
    }


# ---------------- GARCH(1,1) MLE ----------------
def garch_nll(theta: np.ndarray, r: np.ndarray) -> float:
    omega, alpha, beta = theta
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return 1e12
    n = len(r)
    s2 = np.empty(n)
    s2[0] = r.var() + 1e-12
    for t in range(1, n):
        s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
    return float(0.5 * np.sum(np.log(s2) + r**2 / s2))


def garch_fit(r: np.ndarray) -> tuple[float, float, float, float]:
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    v = r.var() + 1e-12
    x0 = np.array([v * 0.05, 0.05, 0.90])
    res = minimize(
        garch_nll, x0, args=(r,), method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-8, "fatol": 1e-8}
    )
    om, al, be = res.x
    # sigma2 courant après la dernière obs
    s2 = np.empty(len(r))
    s2[0] = r.var() + 1e-12
    for t in range(1, len(r)):
        s2[t] = om + al * r[t - 1] ** 2 + be * s2[t - 1]
    s2[-1] = om + al * r[-1] ** 2 + be * s2[-2]
    return float(om), float(max(al, 0)), float(max(be, 0)), float(s2[-1])


def garch_forecast_path(om: float, al: float, be: float, s2_last: float, h: int) -> np.ndarray:
    out = np.empty(h)
    s2 = s2_last
    for i in range(h):
        s2 = om + (al + be) * s2
        out[i] = np.sqrt(s2)
    return out


def main() -> int:
    ev = pd.read_parquet(V3_DATA / "gate4_events.parquet")
    cl = pd.read_parquet(V3_DATA / "gate4_daily.parquet") if (V3_DATA / "gate4_daily.parquet").exists() else None
    if cl is None:
        c, _ = load_closes_ends()
        daily = {}
        for s in set(DAILY_SYM.values()):
            px = c[s].dropna()
            d = pd.DatetimeIndex(px.index).normalize()
            ser = pd.Series(px.to_numpy(), index=d)
            ser = ser[~ser.index.duplicated(keep="last")]
            daily[s] = np.log(ser).diff()
        cl = pd.DataFrame(daily)
        cl.to_parquet(V3_DATA / "gate4_daily.parquet")
    out: dict = {
        "note": "OOS 2018-2021, walk-forward purgé ; M0 règle fixe, M1 Ridge/Logistic, M2 LightGBM, M3 GARCH vol-target"
    }
    for cand in MODEL_CANDS:
        g = ev[ev["candidate"] == cand].sort_values("date").reset_index(drop=True)
        g = g.dropna(subset=[*FEATS, "net_ret_bps", "gross_ret_bps", "cost_bps_exact"])
        if len(g) == 0:
            continue
        res: dict = {"n_events": len(g)}
        tr_parts, te_parts = [], []
        for y in TEST_YEARS:
            t0 = pd.Timestamp(f"{y}-01-01")
            train = g[
                (pd.DatetimeIndex(g["date"]).year < y) & (pd.DatetimeIndex(g["exit_utc"]) <= t0 - pd.Timedelta(hours=1))
            ]
            test = g[pd.DatetimeIndex(g["date"]).year == y].copy()
            tr_parts.append(train)
            te_parts.append(test)
        # ---------- M0 : règle fixe (trade tous les événements)
        te_all = pd.concat(te_parts, ignore_index=True)
        m0 = eval_trades(
            len(te_all),
            te_all["gross_ret_bps"].to_numpy(),
            te_all["cost_bps_exact"].to_numpy(),
            pd.DatetimeIndex(te_all["date"]),
        )
        res["M0"] = m0

        # ---------- M1/M2 : entraînement fold par fold
        preds = {k: {"g": [], "c": [], "d": [], "sel": []} for k in ("M1_ridge", "M1_logistic", "M2_lgbm")}
        for train, test in zip(tr_parts, te_parts, strict=True):
            if len(train) < 100 or len(test) == 0:
                continue
            Xtr = train[FEATS].to_numpy(float)
            ytr = train["net_ret_bps"].to_numpy(float)
            ycl = (train["net_ret_bps"].to_numpy(float) > 0).astype(int)
            Xte = test[FEATS].to_numpy(float)

            ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            ridge.fit(Xtr, ytr)
            pr = ridge.predict(Xte)

            log = make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=2000))
            log.fit(Xtr, ycl)
            pl = log.predict_proba(Xte)[:, 1]

            lgbs = []
            for seed in range(5):
                mdl = lgb.LGBMRegressor(
                    max_depth=2,
                    num_leaves=4,
                    min_child_samples=30,
                    learning_rate=0.03,
                    n_estimators=120,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=seed,
                    verbose=-1,
                )
                mdl.fit(Xtr, ytr)
                lgbs.append(mdl.predict(Xte))
            pg = np.mean(lgbs, axis=0)

            for key, pred, rule in (("M1_ridge", pr, "gt0"), ("M1_logistic", pl, "gt05"), ("M2_lgbm", pg, "gt0")):
                sel = (pred > 0) if rule == "gt0" else (pred > 0.5)
                preds[key]["g"].extend(test["gross_ret_bps"].to_numpy()[sel])
                preds[key]["c"].extend(test["cost_bps_exact"].to_numpy()[sel])
                preds[key]["d"].extend(pd.DatetimeIndex(test["date"]).to_numpy()[sel])
                preds[key]["sel"].extend(sel.tolist())
        for key in preds:
            gg = np.asarray(preds[key]["g"], float)
            cc = np.asarray(preds[key]["c"], float)
            dd = pd.DatetimeIndex(preds[key]["d"])
            res[key] = eval_trades(len(te_all), gg, cc, dd) if len(gg) else {"n_trades": 0}

        # ---------- M3 : GARCH(1,1) vol-targeting (taille = min(1, σ_train/σ_hat), abstention si σ_hat > q80 train)
        g_all = []
        c_all = []
        d_all = []
        for y in TEST_YEARS:
            t0 = pd.Timestamp(f"{y}-01-01")
            train = g[
                (pd.DatetimeIndex(g["date"]).year < y) & (pd.DatetimeIndex(g["exit_utc"]) <= t0 - pd.Timedelta(hours=1))
            ]
            test = g[pd.DatetimeIndex(g["date"]).year == y].copy()
            if len(train) < 100 or len(test) == 0:
                continue
            sym = DAILY_SYM[cand]
            r_train = cl[sym].dropna()
            r_train = r_train[r_train.index < t0]
            om, al, be, s2_last = garch_fit(r_train.to_numpy())
            path = garch_forecast_path(om, al, be, s2_last, 400)
            fd = pd.date_range(t0, periods=400, freq="D")
            fser = pd.Series(path, index=fd)
            fser = fser.reindex(pd.DatetimeIndex(cl.index)).ffill().dropna()
            sd_train = float(np.nanstd(r_train.to_numpy()))
            s_hat = fser.reindex(pd.DatetimeIndex(test["date"])).to_numpy(float)
            s_hat = np.where(np.isfinite(s_hat), s_hat, np.nan)
            q80 = float(np.nanquantile(s_hat, 0.80)) if np.isfinite(s_hat).sum() > 10 else np.nan
            size = np.clip(sd_train / np.where(s_hat > 0, s_hat, np.nan), 0.0, 1.0)
            size = np.where(np.isfinite(s_hat) & (s_hat <= q80), size, 0.0)
            gg = size * test["gross_ret_bps"].to_numpy(float)
            cc = size * test["cost_bps_exact"].to_numpy(float)
            g_all.append(gg)
            c_all.append(cc)
            d_all.append(pd.DatetimeIndex(test["date"]))
        if g_all:
            res["M3_garch"] = eval_trades(
                len(te_all),
                np.concatenate(g_all),
                np.concatenate(c_all),
                pd.DatetimeIndex(np.concatenate([x.to_numpy() for x in d_all])),
            )
        out[cand] = res
        print(
            cand,
            "M0",
            m0["net_bps_trade"],
            m0["t_net"],
            "| M1r",
            res["M1_ridge"].get("net_bps_trade"),
            "| M1l",
            res["M1_logistic"].get("net_bps_trade"),
            "| M2",
            res["M2_lgbm"].get("net_bps_trade"),
            "| M3",
            res.get("M3_garch", {}).get("net_bps_trade"),
            flush=True,
        )
    save_json("gate4_models.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
