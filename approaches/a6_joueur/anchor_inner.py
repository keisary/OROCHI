"""Benchmark 'ancre' momentum composite (feature mom) + VT10 sur les MEMES fenetres de
validation interne que le tuning PPO (aucun OOS). Sert de reference pour juger si le PPO
ajoute quelque chose au signal momentum.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from approaches.a6_joueur.src import data as D
from approaches.a6_joueur.src.pipeline import apply_vol_target, INNER_TRAIN, INNER_EMBARGO, INNER_VAL
from socle.backtest.metrics import max_drawdown, sharpe, t_stat
from socle.backtest.walkforward import purged_splits


def main():
    panel = D.load_panel()
    ds = D.build_dataset(panel, feature_set="v2")
    T, N, F = ds.features.shape
    splits = list(purged_splits(T, D.PROTO["train"], D.PROTO["test"], D.PROTO["embargo"]))
    folds = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,2,4,6,8,10,12,14,16,18,20,22").split(",")]
    mom = D.FEATURE_NAMES_V2.index("mom")
    for tag, vt in (("mom_raw", None), ("mom_VT10", 0.10), ("mom_VT08", 0.08)):
        rs, turns = [], []
        for k in folds:
            trs, tre, tes, tee = splits[k]
            va_s = trs + INNER_TRAIN + INNER_EMBARGO
            va_e = va_s + INNER_VAL
            # poids : score mom z (feature deja z-scoree cross-section), normalise |w|1=1
            sc = ds.features[va_s:va_e, :, mom].astype(np.float64)
            sc = np.where(ds.elig[va_s:va_e], sc, 0.0)
            w = sc - sc.mean(axis=1, keepdims=True)
            den = np.abs(w).sum(axis=1, keepdims=True)
            w = np.where(den > 1e-12, w / np.maximum(den, 1e-12), 0.0)
            if vt is not None:
                sc_tr = ds.features[trs:trs + INNER_TRAIN, :, mom].astype(np.float64)
                sc_tr = np.where(ds.elig[trs:trs + INNER_TRAIN], sc_tr, 0.0)
                wtr = sc_tr - sc_tr.mean(axis=1, keepdims=True)
                dtr = np.abs(wtr).sum(axis=1, keepdims=True)
                wtr = np.where(dtr > 1e-12, wtr / np.maximum(dtr, 1e-12), 0.0)
                rtr = (wtr * ds.ret_next[trs:trs + INNER_TRAIN]).sum(axis=1) \
                      - np.abs(np.diff(wtr, axis=0, prepend=np.zeros((1, N)))).sum(axis=1) * 6e-4 \
                      - (wtr * ds.funding[trs:trs + INNER_TRAIN]).sum(axis=1)
                w, _ = apply_vol_target(w, ds.ret_next[va_s:va_e], ds.funding[va_s:va_e], rtr[-60:], target=vt)
            r = (w * ds.ret_next[va_s:va_e]).sum(axis=1) \
                - np.abs(np.diff(w, axis=0, prepend=np.zeros((1, N)))).sum(axis=1) * 6e-4 \
                - (w * ds.funding[va_s:va_e]).sum(axis=1)
            rs.append(r)
            turns.append(np.abs(np.diff(w, axis=0, prepend=np.zeros((1, N)))).sum(axis=1).mean())
        rr = np.concatenate(rs)
        print(f"{tag:10s} pooled Sharpe {sharpe(rr):6.3f} t {t_stat(rr):5.2f} DD {max_drawdown(np.cumprod(1+rr)):.3f} turn {np.mean(turns):.3f} mean {rr.mean()*1e4:.1f}bps")


if __name__ == "__main__":
    main()
