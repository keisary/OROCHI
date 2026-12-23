"""Diagnostic A6 v0 : rejoue A6-E01 (code v0 inchange, seeds 0,1,2) sur CPU en parallele
et sauve poids OOS par fold/seed + diagnostics pour analyse post-hoc.

Usage :
    PY313 -m approaches.a6_joueur.diag_v0 --workers 12 --out approaches/a6_joueur/results/diag_e01.npz
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from approaches.a6_joueur.src import data as D  # noqa: E402
from approaches.a6_joueur.src.env import make_fold_tensors, rollout_deterministic, slots_to_full_weights  # noqa: E402
from approaches.a6_joueur.src.ppo import train_ppo  # noqa: E402
from approaches.a6_joueur.src.walkforward import _renorm_rows, evaluate_oos  # noqa: E402
from socle.backtest.walkforward import purged_splits  # noqa: E402

_DS = None
_SEEDS = (0, 1, 2)
_DEVICE = "cpu"


def _init(seeds, device="cpu"):
    global _DS, _SEEDS, _DEVICE
    _SEEDS = tuple(int(s) for s in seeds)
    _DEVICE = str(device)
    torch.set_num_threads(1)
    panel = D.load_panel()
    _DS = D.build_dataset(panel)


def _run_fold(k: int):
    ds = _DS
    T, N, F = ds.features.shape
    splits = list(purged_splits(T, D.PROTO["train"], D.PROTO["test"], D.PROTO["embargo"]))
    trs, tre, tes, tee = splits[k]
    train_fold = make_fold_tensors(ds, trs, tre, _DEVICE)
    test_fold = make_fold_tensors(ds, tes, tee, _DEVICE)
    seed_ws, train_sharpes, train_means = [], [], []
    for s in _SEEDS:
        actor, _ = train_ppo(train_fold, seed=int(s), device=_DEVICE, n_features=F, verbose=False)
        w_test, _rw, r_test, t_test, _si = rollout_deterministic(actor, test_fold)
        w_full = slots_to_full_weights(w_test, test_fold).cpu().numpy().astype(np.float64)
        seed_ws.append(w_full)
        w_tr, _r, r_tr, _t, _si2 = rollout_deterministic(actor, train_fold)
        r = r_tr.cpu().numpy().astype(np.float64)
        train_means.append(float(r.mean()))
        train_sharpes.append(float(r.mean() / (r.std(ddof=1) + 1e-12) * np.sqrt(365.0)))
    ens = _renorm_rows(np.mean(np.stack(seed_ws, axis=0), axis=0))
    return {
        "k": k, "trs": int(trs), "tre": int(tre), "tes": int(tes), "tee": int(tee),
        "ens": ens.astype(np.float32), "seeds": np.stack(seed_ws).astype(np.float32),
        "train_mean_rnet": train_means, "train_sharpe": train_sharpes,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--out", default=str(ROOT / "approaches/a6_joueur/results/diag_e01.npz"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    t0 = time.time()
    panel = D.load_panel()
    ds = D.build_dataset(panel)
    T, N, F = ds.features.shape
    splits = list(purged_splits(T, D.PROTO["train"], D.PROTO["test"], D.PROTO["embargo"]))
    nfold = len(splits)
    print(f"[diag] dataset T={T} N={N} F={F} folds={nfold} workers={args.workers}", flush=True)
    weights = np.zeros((T, N), dtype=np.float64)
    covered = np.zeros(T, dtype=bool)
    seed_ws = [None] * nfold
    fold_diag = [None] * nfold
    seeds = tuple(int(s) for s in args.seeds.split(","))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(seeds, args.device)) as ex:
        for res in ex.map(_run_fold, range(nfold)):
            k = res["k"]
            tes, tee = res["tes"], res["tee"]
            weights[tes:tee] = res["ens"]
            covered[tes:tee] = True
            seed_ws[k] = res["seeds"]
            fold_diag[k] = {kk: res[kk] for kk in ("k", "trs", "tre", "tes", "tee", "train_mean_rnet", "train_sharpe")}
            print(f"[diag] fold {k:2d} done ({time.time() - t0:.0f}s) train_sharpe={np.round(res['train_sharpe'], 2)}", flush=True)
    ev = evaluate_oos(ds, weights, covered, n_trials=2)
    print("[diag] E01 replay summary:", {k: round(v, 4) if isinstance(v, float) else v for k, v in ev["summary"].items()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seed_arr = np.empty(len(seed_ws), dtype=object)
    for i, a in enumerate(seed_ws):
        seed_arr[i] = a
    np.savez_compressed(
        out, weights=weights.astype(np.float32), covered=covered,
        seed_weights=seed_arr,
        fold_diag=np.array(fold_diag, dtype=object),
        dates=np.array([str(d.date()) for d in ds.dates]),
        symbols=np.array(ds.symbols),
    )
    print(f"[diag] saved {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
