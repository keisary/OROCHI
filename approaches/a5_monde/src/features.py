"""Features causales A5 (prix uniquement, pour partage reel/synthetique).

Toute feature a la date t n'utilise que les rendements <= t :
- ret_k  = rendement compose sur k jours (log-sum) ;
- vol_k  = ecart-type rolling k jours du rendement 1 jour.
Le label a t est le rendement t -> t+1 (z-score cross-sectionnel par date).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS = ["ret_1", "ret_3", "ret_7", "ret_14", "ret_20", "vol_7", "vol_20"]


def compute_features(rets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Rendements larges (dates x symboles) -> dict de features larges causales."""
    logr = np.log1p(rets.clip(lower=-0.99))
    f: dict[str, pd.DataFrame] = {}
    f["ret_1"] = rets.copy()
    for k in (3, 7, 14, 20):
        f[f"ret_{k}"] = np.expm1(logr.rolling(k, min_periods=k).sum())
    f["vol_7"] = rets.rolling(7, min_periods=7).std()
    f["vol_20"] = rets.rolling(20, min_periods=20).std()
    return {c: f[c] for c in FEATURE_COLS}


def forward_returns(rets: pd.DataFrame) -> pd.DataFrame:
    """Rendement realise a t+1 (label)."""
    return rets.shift(-1)


def build_dataset(rets: pd.DataFrame, eligible: pd.DataFrame | None = None,
                  dates: pd.DatetimeIndex | list | None = None,
                  winsor: float = 3.0, require_label: bool = True) -> pd.DataFrame:
    """Empile (date, symbole) -> features + label z-score cross-sectionnel.

    ``eligible`` : masque bool (dates x symboles) ; ``dates`` : sous-ensemble de dates.
    ``require_label=False`` : garde les lignes sans rendement futur (dates de test en fin
    de panel) pour pouvoir predire ; ``y`` et ``fwd_ret`` sont alors NaN.
    Retourne un DataFrame avec colonnes [date, symbol, FEATURE_COLS..., y, fwd_ret].
    Le z-score du label est calcule par date sur les lignes disponibles (winsorise).
    """
    feats = compute_features(rets)
    fwd = forward_returns(rets)
    if dates is None:
        dates = rets.index
    else:
        dates = pd.DatetimeIndex(dates)
    cols = rets.columns
    F = np.stack([feats[c].reindex(index=dates, columns=cols).to_numpy(dtype=np.float64)
                  for c in FEATURE_COLS], axis=-1)  # (T, S, K)
    Y = fwd.reindex(index=dates, columns=cols).to_numpy(dtype=np.float64)
    if eligible is not None:
        M = eligible.reindex(index=dates, columns=cols).fillna(False).to_numpy(dtype=bool)
    else:
        M = np.ones(Y.shape, dtype=bool)
    valid = M & np.isfinite(F).all(axis=-1)
    if require_label:
        valid = valid & np.isfinite(Y)
    T, S = Y.shape
    rows_X, rows_y, rows_fwd, rows_date, rows_sym = [], [], [], [], []
    for t in range(T):
        idx = np.where(valid[t])[0]
        if idx.size < 2:
            continue
        y = Y[t, idx]
        fin = np.isfinite(y)
        if fin.sum() < 2:
            if require_label:
                continue
            z = np.full(idx.size, np.nan)
        else:
            mu = y[fin].mean()
            sd = y[fin].std()
            if not np.isfinite(sd) or sd <= 1e-12:
                if require_label:
                    continue
                z = np.full(idx.size, np.nan)
            else:
                z = np.full(idx.size, np.nan)
                z[fin] = np.clip((y[fin] - mu) / sd, -winsor, winsor)
        rows_X.append(F[t, idx])
        rows_y.append(z)
        rows_fwd.append(y)
        rows_date.extend([dates[t]] * idx.size)
        rows_sym.extend([cols[j] for j in idx])
    if not rows_X:
        return pd.DataFrame(columns=["date", "symbol", *FEATURE_COLS, "y", "fwd_ret"])
    X = np.concatenate(rows_X, axis=0)
    out = pd.DataFrame(X, columns=FEATURE_COLS)
    out.insert(0, "symbol", rows_sym)
    out.insert(0, "date", rows_date)
    out["y"] = np.concatenate(rows_y)
    out["fwd_ret"] = np.concatenate(rows_fwd)
    return out


def daily_ic(df: pd.DataFrame, score_col: str = "score",
             target_col: str = "fwd_ret") -> dict:
    """IC cross-sectionnel moyen (Spearman par date) + t-stat de l'IC moyen.

    Utilise une moyenne de rangs par date (equivalente a Spearman si pas d'ex-aequo).
    """
    ics = []
    for _, g in df.groupby("date", sort=True):
        if len(g) < 3:
            continue
        s = g[score_col].rank()
        y = g[target_col].rank()
        if s.std() == 0 or y.std() == 0:
            continue
        ics.append(float(np.corrcoef(s.to_numpy(), y.to_numpy())[0, 1]))
    if not ics:
        return {"ic_mean": 0.0, "ic_t": 0.0, "n_days": 0}
    a = np.asarray(ics)
    sd = a.std(ddof=1) if a.size > 1 else 0.0
    t = float(a.mean() / (sd / np.sqrt(a.size))) if sd > 0 else 0.0
    return {"ic_mean": float(a.mean()), "ic_t": t, "n_days": int(a.size)}
