"""A3 PPO-PF — données de décision : étapes espacées de `stride` barres, rendement open→open
(entrée open_{t+1}, sortie open_{t+1+stride}), spread à la barre d'exécution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from approaches.a2_cgat.src.dataset import HORIZONS, load_panel3d
from socle.config import DEV_END

ROOT = Path(__file__).resolve().parents[3]


@dataclass
class Steps:
    tf: str
    stride: int
    horizons: tuple[int, ...]
    idx: np.ndarray  # (K,) positions dans le panneau (grille complète)
    dates: np.ndarray  # (K,) dates de décision
    dates_all: np.ndarray  # (D,) grille complète
    symbols: list[str]
    X: np.ndarray  # (K, S, F) float32
    RF: np.ndarray  # (K, S) float32 : open[d+1+stride] / open[d+1] − 1
    SP: np.ndarray  # (K, S) float32 : spread_bps à la barre d'exécution d+1
    mask: np.ndarray  # (K, S) bool : instrument présent à d ET RF fini


def load_steps(tf: str, stride: int, root: Path = ROOT) -> Steps:
    """Construit les étapes de décision à partir des features/labels (a2.dataset) + opens."""
    p3 = load_panel3d(tf, root)
    p = pd.read_parquet(root / f"data/panels/fx_{tf}.parquet", columns=["ts", "symbol", "open", "spread_bps"])
    p = p[p["ts"] <= DEV_END].copy()
    p["ts"] = p["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    opens = p.pivot(index="ts", columns="symbol", values="open").reindex(p3.dates)[p3.symbols]
    spread = p.pivot(index="ts", columns="symbol", values="spread_bps").reindex(p3.dates)[p3.symbols]
    o_next = opens.shift(-1)
    o_end = opens.shift(-(1 + stride))
    rf = (o_end / o_next - 1.0).to_numpy(dtype=np.float32)
    sp = spread.shift(-1).to_numpy(dtype=np.float32)
    D = len(p3.dates)
    idx = np.arange(0, D - (stride + 1), stride)
    mask = p3.M[idx] & np.isfinite(rf[idx])
    return Steps(
        tf=tf,
        stride=stride,
        horizons=HORIZONS[tf],
        idx=idx,
        dates=p3.dates[idx],
        dates_all=p3.dates,
        symbols=p3.symbols,
        X=p3.X[idx],
        RF=rf[idx],
        SP=sp[idx],
        mask=mask,
    )


def fold_steps(steps: Steps, i_range: np.ndarray) -> Steps:
    """Étapes dont l'indice de grille tombe dans i_range (ex. fold.i_train / i_test)."""
    lo, hi = int(np.min(i_range)), int(np.max(i_range))
    sel = (steps.idx >= lo) & (steps.idx <= hi)
    return Steps(
        tf=steps.tf,
        stride=steps.stride,
        horizons=steps.horizons,
        idx=steps.idx[sel],
        dates=steps.dates[sel],
        dates_all=steps.dates_all,
        symbols=steps.symbols,
        X=steps.X[sel],
        RF=steps.RF[sel],
        SP=steps.SP[sel],
        mask=steps.mask[sel],
    )
