"""B1 — décomposition de la loss multitâche (MSE L1 / CE L3 / MSE L5) sur fold 0 de A1-E01 et A2-E01.

Rejoue l'entraînement du fold 0 (mêmes données, même seed, même boucle que `train_model`)
et journalise, époque par époque, la perte par composante (train et valid), pour identifier la tête
qui fait baisser la loss totale. AUCUN hold-out (fold 0 = 2015-01 → 2016-12 train ; valid 2017-01 →
2017-03 ; test 2017-04 → 2017-10, DEV).

Sortie : reports/diag/b1_loss_decomp.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from approaches.a1_mhtn.configs import TRIALS as A1_TRIALS  # noqa: E402
from approaches.a1_mhtn.src.dataset import build_samples, load_panel  # noqa: E402
from approaches.a1_mhtn.src.evaluate import _std_y5 as _std_y5_a1  # noqa: E402
from approaches.a1_mhtn.src.train import build_model as build_a1  # noqa: E402
from approaches.a2_cgat.configs import TRIALS as A2_TRIALS  # noqa: E402
from approaches.a2_cgat.src.dataset import load_panel3d  # noqa: E402
from approaches.a2_cgat.src.evaluate import _std_y5 as _std_y5_a2  # noqa: E402
from approaches.a2_cgat.src.evaluate import graph_for  # noqa: E402
from approaches.a2_cgat.src.train import build_model as build_a2  # noqa: E402
from diagnostics.diag_common import ensure_out  # noqa: E402
from socle.walkforward import purged_folds  # noqa: E402


def mse_(pred, target):
    m = torch.isfinite(pred) & torch.isfinite(target)
    if m.sum() == 0:
        return pred.sum() * 0.0
    return ((pred[m] - target[m]) ** 2).mean()


def ce_(logits, target):
    m = target >= 0
    if m.sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits[m], target[m].long())


def comps_a1(out, y1, y3, y5):
    H = y1.shape[1]
    c1 = torch.stack([mse_(out["l1"][:, j], y1[:, j]) for j in range(H)]).mean()
    c3 = torch.stack([ce_(out["l3"][:, j], y3[:, j]) for j in range(H)]).mean()
    c5 = torch.stack([mse_(out["l5"][:, j], y5[:, j]) for j in range(H)]).mean()
    return c1, c3, c5


def comps_a2(out, y1, y3, y5):
    H = y1.shape[-1]
    l1 = out["l1"].reshape(-1, H)
    l3 = out["l3"].reshape(-1, H, 3)
    l5 = out["l5"].reshape(-1, H)
    y1f = y1.reshape(-1, H)
    y3f = y3.reshape(-1, H)
    y5f = y5.reshape(-1, H)
    c1 = torch.stack([mse_(l1[:, j], y1f[:, j]) for j in range(H)]).mean()
    c3 = torch.stack([ce_(l3[:, j], y3f[:, j]) for j in range(H)]).mean()
    c5 = torch.stack([mse_(l5[:, j], y5f[:, j]) for j in range(H)]).mean()
    return c1, c3, c5


def run_a1() -> dict:
    cfg = A1_TRIALS["A1-E01"]
    panel = load_panel("1h")
    dates = panel.dates
    folds = purged_folds(pd_dt(dates), h=max(panel.horizons))
    fold = folds[0]
    T, stride = int(cfg["T"]), int(cfg["stride"])
    tr = build_samples(panel, dates[fold.i_train][::stride], T)
    va = build_samples(panel, dates[fold.i_valid][::stride], T)
    te = build_samples(panel, dates[fold.i_test][::stride], T)
    keep = np.isfinite(tr.Y1).any(axis=1)
    tr_x, tr_y1, tr_y3, tr_y5 = tr.X[keep], tr.Y1[keep], tr.Y3[keep], tr.Y5[keep]
    y5_tr, y5_va, y5_te = _std_y5_a1(tr_y5, va.Y5, te.Y5)
    y1_tr = np.clip(tr_y1, -3.0, 3.0).astype(np.float32)
    y1_va = np.clip(va.Y1, -3.0, 3.0).astype(np.float32)
    y1_te = np.clip(te.Y1, -3.0, 3.0).astype(np.float32)

    n_feat = int(tr_x.shape[2])
    model = build_a1(n_feat, panel.horizons, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    bs = int(cfg.get("batch_size", 256))
    max_epochs = int(cfg.get("max_epochs", 6))
    patience = int(cfg.get("patience", 2))
    torch.manual_seed(int(cfg["seed"]))
    g = torch.Generator().manual_seed(int(cfg["seed"]))

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a))

    Xtr_t, Y1tr_t, Y3tr_t, Y5tr_t = t(tr_x), t(y1_tr), t(tr_y3), t(y5_tr)
    Xva_t, Y1va_t, Y3va_t, Y5va_t = t(va.X), t(y1_va), t(va.Y3), t(y5_va)
    hist, best = [], {"val": float("inf"), "state": None, "epoch": -1}
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        acc = np.zeros(3)
        nb = 0
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            out = model(Xtr_t[idx])
            c1, c3, c5 = comps_a1(out, Y1tr_t[idx], Y3tr_t[idx], Y5tr_t[idx])
            loss = c1 + c3 + c5
            opt.zero_grad()
            loss.backward()
            opt.step()
            acc += np.array([float(c1.detach()), float(c3.detach()), float(c5.detach())]) * len(idx)
            nb += len(idx)
        model.eval()
        with torch.no_grad():
            ov = model(Xva_t)
            v1, v3, v5 = comps_a1(ov, Y1va_t, Y3va_t, Y5va_t)
            v = float(v1 + v3 + v5)
        rec = {
            "epoch": ep,
            "train": {
                "l1": float(acc[0] / nb),
                "l3": float(acc[1] / nb),
                "l5": float(acc[2] / nb),
                "total": float(acc.sum() / nb),
            },
            "valid": {"l1": float(v1), "l3": float(v3), "l5": float(v5), "total": v},
        }
        hist.append(rec)
        print(
            "A1 ep",
            ep,
            {k: round(x, 4) for k, x in rec["train"].items()},
            {k: round(x, 4) for k, x in rec["valid"].items()},
            flush=True,
        )
        if v < best["val"]:
            best = {"val": v, "state": {k: vv.detach().clone() for k, vv in model.state_dict().items()}, "epoch": ep}
        elif ep - best["epoch"] >= patience:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        ot = model(t(te.X))
        t1, t3, t5 = comps_a1(ot, t(y1_te), t(te.Y3), t(y5_te))
    return {
        "trial": "A1-E01",
        "tf": "1h",
        "fold": 0,
        "epochs": hist,
        "best_epoch": best["epoch"],
        "test_after_best": {"l1": float(t1), "l3": float(t3), "l5": float(t5), "total": float(t1 + t3 + t5)},
    }


def run_a2() -> dict:
    cfg = A2_TRIALS["A2-E01"]
    panel = load_panel3d("4h")
    folds = purged_folds(pd_dt(panel.dates), h=max(panel.horizons))
    fold = folds[0]
    stride = int(cfg["stride"])
    i_tr, i_va, i_te = fold.i_train[::stride], fold.i_valid[::stride], fold.i_test[::stride]
    Xtr, Y1tr, Y3tr, Y5tr = panel.X[i_tr], panel.Y1[i_tr], panel.Y3[i_tr], panel.Y5[i_tr]
    Xva, Y1va, Y3va, Y5va = panel.X[i_va], panel.Y1[i_va], panel.Y3[i_va], panel.Y5[i_va]
    Xte = panel.X[i_te]
    keep = np.isfinite(Y1tr).any(axis=(1, 2))
    y5_tr, y5_va, _ = _std_y5_a2(Y5tr[keep], Y5va, Y5va)
    y5_te = _std_y5_a2(Y5tr[keep], Y5va, panel.Y5[i_te])[2]
    y1_tr = np.clip(Y1tr[keep], -3.0, 3.0).astype(np.float32)
    y1_va = np.clip(Y1va, -3.0, 3.0).astype(np.float32)
    y1_te = np.clip(panel.Y1[i_te], -3.0, 3.0).astype(np.float32)
    graph = graph_for(panel)
    adj = graph["adj"]

    model = build_a2(int(Xtr.shape[2]), int(Xtr.shape[1]), int(adj.shape[0]), panel.horizons, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    bs = int(cfg.get("batch_dates", 64))
    max_epochs = int(cfg.get("max_epochs", 10))
    patience = int(cfg.get("patience", 3))
    torch.manual_seed(int(cfg["seed"]))
    g = torch.Generator().manual_seed(int(cfg["seed"]))

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a))

    Xtr_t, Y1tr_t, Y3tr_t, Y5tr_t = t(Xtr[keep]), t(y1_tr), t(Y3tr[keep]), t(y5_tr)
    Xva_t, Y1va_t, Y3va_t, Y5va_t = t(Xva), t(y1_va), t(Y3va), t(y5_va)
    adj_t = torch.from_numpy(adj)
    hist, best = [], {"val": float("inf"), "state": None, "epoch": -1}
    N = len(Xtr_t)
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(N, generator=g)
        acc = np.zeros(3)
        nb = 0
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            out = model(Xtr_t[idx], adj_t)
            c1, c3, c5 = comps_a2(out, Y1tr_t[idx], Y3tr_t[idx], Y5tr_t[idx])
            loss = c1 + c3 + c5
            opt.zero_grad()
            loss.backward()
            opt.step()
            acc += np.array([float(c1.detach()), float(c3.detach()), float(c5.detach())]) * len(idx)
            nb += len(idx)
        model.eval()
        with torch.no_grad():
            ov = model(Xva_t, adj_t)
            v1, v3, v5 = comps_a2(ov, Y1va_t, Y3va_t, Y5va_t)
            v = float(v1 + v3 + v5)
        rec = {
            "epoch": ep,
            "train": {
                "l1": float(acc[0] / nb),
                "l3": float(acc[1] / nb),
                "l5": float(acc[2] / nb),
                "total": float(acc.sum() / nb),
            },
            "valid": {"l1": float(v1), "l3": float(v3), "l5": float(v5), "total": v},
        }
        hist.append(rec)
        print(
            "A2 ep",
            ep,
            {k: round(x, 4) for k, x in rec["train"].items()},
            {k: round(x, 4) for k, x in rec["valid"].items()},
            flush=True,
        )
        if v < best["val"]:
            best = {"val": v, "state": {k: vv.detach().clone() for k, vv in model.state_dict().items()}, "epoch": ep}
        elif ep - best["epoch"] >= patience:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        ot = model(t(Xte), adj_t)
        t1, t3, t5 = comps_a2(ot, t(y1_te), t(panel.Y3[i_te]), t(y5_te))
    return {
        "trial": "A2-E01",
        "tf": "4h",
        "fold": 0,
        "epochs": hist,
        "best_epoch": best["epoch"],
        "test_after_best": {"l1": float(t1), "l3": float(t3), "l5": float(t5), "total": float(t1 + t3 + t5)},
    }


def pd_dt(dates):
    return pd.DatetimeIndex(dates)


def main() -> int:
    ensure_out()
    torch.set_num_threads(8)
    out = {"A1-E01": run_a1(), "A2-E01": run_a2()}
    (ROOT / "reports" / "diag" / "b1_loss_decomp.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote b1_loss_decomp.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
