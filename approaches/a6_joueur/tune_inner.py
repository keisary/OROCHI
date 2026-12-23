"""Nested tuning A6 v2 : grille evaluee UNIQUEMENT en validation interne (dans les fenetres
train des folds : 270 j train / 7 j embargo / 87 j val). Aucun retour OOS n'est calcule ici.

Les essais OOS (trials.jsonl) ne sont pre-enregistres qu'apres ce tuning.

Usage : PY313 -m approaches.a6_joueur.tune_inner [--workers 12] [--folds 0,2,...,22] [--seeds 0,1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a6_joueur.src import data as D  # noqa: E402
from approaches.a6_joueur.src.pipeline import run_inner_grid  # noqa: E402

RES = ROOT / "approaches/a6_joueur/results"

VT10 = {"vt_target": 0.10, "vt_lookback": 30, "vt_cap": 2.0, "vt_floor": 0.2}
VT08 = {"vt_target": 0.08, "vt_lookback": 30, "vt_cap": 2.0, "vt_floor": 0.2}
MOM = 7  # index de "mom" dans FEATURE_NAMES_V2


def grid_stage2() -> list[dict]:
    """Etape 2 (nested inner aussi) : prior momentum renforce, regularisation, svt 8-10 %."""
    base = {"smooth": 0.2, "prior_scale": 2.0, "prior_idx": MOM}
    g = []
    g.append({"id": "s2_pr1.5", "ppo_kwargs": {**base, "prior_scale": 1.5}, "overlay": VT10})
    g.append({"id": "s2_pr2.0", "ppo_kwargs": dict(base), "overlay": VT10})
    g.append({"id": "s2_pr3.0", "ppo_kwargs": {**base, "prior_scale": 3.0}, "overlay": VT10})
    g.append({"id": "s2_pr2.0_sm0.3", "ppo_kwargs": {**base, "smooth": 0.3}, "overlay": VT10})
    g.append({"id": "s2_pr2.0_vt08", "ppo_kwargs": dict(base), "overlay": VT08})
    g.append({"id": "s2_pr2.0_cap08", "ppo_kwargs": {**base, "cap": 0.08}, "overlay": VT10})
    g.append({"id": "s2_pr2.0_it20", "ppo_kwargs": {**base, "iterations": 20}, "overlay": VT10})
    g.append({"id": "s2_pr2.0_it60", "ppo_kwargs": {**base, "iterations": 60}, "overlay": VT10})
    g.append({"id": "s2_pr2.0_lr1e-3", "ppo_kwargs": {**base, "lr": 1e-3}, "overlay": VT10})
    g.append({"id": "s2_pr2.0_head02", "ppo_kwargs": {**base, "head_init_std": 0.02}, "overlay": VT10})
    g.append({"id": "s2_pr2.0_alpha0", "ppo_kwargs": {**base, "init_alpha": 0.0}, "overlay": VT10})
    g.append({"id": "s2_pr2.0_alpha0_it20", "ppo_kwargs": {**base, "init_alpha": 0.0, "iterations": 20}, "overlay": VT10})
    return g


def grid() -> list[dict]:
    g = []
    g.append({"id": "v2_base", "ppo_kwargs": {}, "overlay": None})
    g.append({"id": "v2_sm0.1", "ppo_kwargs": {"smooth": 0.1}, "overlay": None})
    g.append({"id": "v2_sm0.2", "ppo_kwargs": {"smooth": 0.2}, "overlay": None})
    g.append({"id": "v2_sm0.3", "ppo_kwargs": {"smooth": 0.3}, "overlay": None})
    g.append({"id": "v2_sm0.2_vt10", "ppo_kwargs": {"smooth": 0.2}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_cap08_vt10", "ppo_kwargs": {"smooth": 0.2, "cap": 0.08}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_vt08", "ppo_kwargs": {"smooth": 0.2}, "overlay": VT08})
    g.append({"id": "v2_sm0.2_pr0.5_vt10", "ppo_kwargs": {"smooth": 0.2, "prior_scale": 0.5, "prior_idx": MOM}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_pr1.0_vt10", "ppo_kwargs": {"smooth": 0.2, "prior_scale": 1.0, "prior_idx": MOM}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_pr0.5_cap08_vt10", "ppo_kwargs": {"smooth": 0.2, "prior_scale": 0.5, "prior_idx": MOM, "cap": 0.08}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_h32_it60_vt10", "ppo_kwargs": {"smooth": 0.2, "hidden": 32, "iterations": 60}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_linear_vt10", "ppo_kwargs": {"smooth": 0.2, "linear_actor": True}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_var3_vt10", "ppo_kwargs": {"smooth": 0.2, "var_scale": 3.0}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_pr0.5_vt10_it60", "ppo_kwargs": {"smooth": 0.2, "prior_scale": 0.5, "prior_idx": MOM, "iterations": 60}, "overlay": VT10})
    g.append({"id": "v2_sm0.2_pr0.5_vt08", "ppo_kwargs": {"smooth": 0.2, "prior_scale": 0.5, "prior_idx": MOM}, "overlay": VT08})
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--folds", default="0,2,4,6,8,10,12,14,16,18,20,22")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--feature-set", default="v2")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--ids", default=None, help="sous-ensemble d'ids (reprise)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    cfg = grid() if args.stage == 1 else grid_stage2()
    if args.out is None:
        args.out = str(RES / ("tune_inner_v2.json" if args.stage == 1 else "tune_inner_v2_stage2.json"))
    if args.ids:
        want = set(args.ids.split(","))
        cfg = [c for c in cfg if c["id"] in want]
    # configs "v1 features" : feature_set passe par le pool ; on lance separement si besoin
    folds = [int(x) for x in args.folds.split(",")]
    seeds = tuple(int(x) for x in args.seeds.split(","))
    t0 = time.time()
    res = run_inner_grid(args.feature_set, cfg, folds=folds, seeds=seeds, workers=args.workers, verbose=True)
    out = {"feature_set": args.feature_set, "folds": folds, "seeds": list(seeds), "elapsed_s": round(time.time() - t0, 1),
           "results": res}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[tune] -> {args.out} ({out['elapsed_s']}s)")
    ranked = sorted(res, key=lambda r: r["val_sharpe_pooled"], reverse=True)
    for r in ranked[:8]:
        print(f"  {r['id']:28s} pooled {r['val_sharpe_pooled']:6.3f} fold_mean {r['val_sharpe_fold_mean']:6.3f} "
              f"pos {r['val_sharpe_fold_pos']}/{r['n_folds']} dd {r['val_maxdd_pooled']:.3f} turn {r['val_turnover']:.3f}")


if __name__ == "__main__":
    main()
