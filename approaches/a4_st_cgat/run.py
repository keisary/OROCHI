"""A4 ST-CGAT — CLI : `python -m approaches.a4_st_cgat.run --exp A4-E01 [--seeds 1] [--folds 1]`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from approaches.a4_st_cgat.configs import EXPERIMENTS  # noqa: E402
from approaches.a4_st_cgat.train import run_experiment  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--note", default=None)
    args = ap.parse_args()
    lock = Path("C:/tmp/gpu.lock")
    if lock.exists():
        print("GPU LOCK présent :", lock.read_text(errors="replace")[:200], flush=True)
    cfg = dict(EXPERIMENTS[args.exp])
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    if args.folds is not None:
        cfg["max_folds"] = args.folds
    if args.note:
        cfg["agent_note"] = args.note
    print(f"[{args.exp}] cfg={json.dumps(cfg, ensure_ascii=False)}", flush=True)
    t0 = time.time()
    run_experiment(args.exp, cfg)
    print("done in", round(time.time() - t0, 1), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
