"""B4 — activation CUDA (GTX 1660 Ti) : test de disponibilité + benchmark CPU vs GPU par pas d'entraînement.

Mesure : 20 pas (forward + backward + step AdamW) sur des lots de tailles réalistes de A1 (B=256, T=24,
F=96) et A2 (B=64 dates, 25 instruments, F=100). Sortie : reports/diag/b4_cuda_bench.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from approaches.a1_mhtn.src.model import MHTN  # noqa: E402
from approaches.a2_cgat.src.graph import build_graph  # noqa: E402
from approaches.a2_cgat.src.model import CGAT  # noqa: E402
from diagnostics.diag_common import ensure_out  # noqa: E402


def bench_a1(device: torch.device, n_steps: int = 20) -> dict:
    torch.manual_seed(0)
    model = MHTN(96, (1, 4, 8, 24), channels=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(256, 24, 96, device=device)
    y1 = torch.randn(256, 4, device=device)
    y3 = torch.randint(0, 3, (256, 4), device=device)
    y5 = torch.randn(256, 4, device=device)

    def loss_fn():
        o = model(x)
        return (
            torch.nn.functional.mse_loss(o["l1"], y1)
            + torch.nn.functional.cross_entropy(o["l3"].reshape(-1, 3), y3.reshape(-1))
            + torch.nn.functional.mse_loss(o["l5"], y5)
        )

    # warmup
    for _ in range(2):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n_steps
    return {"sec_per_step": dt, "params": sum(p.numel() for p in model.parameters())}


def bench_a2(device: torch.device, n_steps: int = 20) -> dict:
    torch.manual_seed(0)
    symbols = [
        "EURUSD",
        "USDJPY",
        "GBPUSD",
        "EURJPY",
        "USDCHF",
        "EURCHF",
        "USDCAD",
        "GBPJPY",
        "AUDUSD",
        "EURGBP",
        "EURAUD",
        "AUDJPY",
        "EURCAD",
        "NZDUSD",
        "CHFJPY",
        "CADJPY",
        "USDSGD",
        "GBPCHF",
        "GBPAUD",
        "GBPCAD",
        "AUDCAD",
        "AUDNZD",
        "EURNZD",
        "XAUUSD",
        "XAGUSD",
    ]
    g = build_graph(symbols, self_loops=True)
    adj = torch.from_numpy(g["adj"]).to(device)
    model = CGAT(100, 25, g["n_nodes"], (1, 2, 6, 12), d=32, heads=2, layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(64, 25, 100, device=device)
    y1 = torch.randn(64, 25, 4, device=device)
    y3 = torch.randint(0, 3, (64, 25, 4), device=device)
    y5 = torch.randn(64, 25, 4, device=device)

    def loss_fn():
        o = model(x, adj)
        return (
            torch.nn.functional.mse_loss(o["l1"].reshape(-1), y1.reshape(-1))
            + torch.nn.functional.cross_entropy(o["l3"].reshape(-1, 3), y3.reshape(-1))
            + torch.nn.functional.mse_loss(o["l5"].reshape(-1), y5.reshape(-1))
        )

    for _ in range(2):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n_steps
    return {"sec_per_step": dt, "params": sum(p.numel() for p in model.parameters())}


def main() -> int:
    ensure_out()
    out = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        out["vram_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e6, 1)
    devs = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for name, fn in (("A1_MHTN", bench_a1), ("A2_CGAT", bench_a2)):
        res = {}
        for d in devs:
            torch.set_num_threads(8)
            r = fn(d)
            res[d.type] = r
            print(name, d.type, f"{r['sec_per_step'] * 1000:.2f} ms/step", flush=True)
        if "cuda" in res:
            res["speedup_gpu_vs_cpu"] = res["cpu"]["sec_per_step"] / res["cuda"]["sec_per_step"]
        out[name] = res
    (ROOT / "reports" / "diag" / "b4_cuda_bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
