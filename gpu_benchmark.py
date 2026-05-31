#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gpu_benchmark.py
================

Device-aware (CPU / CUDA) benchmark for the matrix-free DL-GREML solvers.

The matrix-free formulation only ever needs `x -> V x` (an `O(N*M)` matmul), so it
maps directly onto a GPU with no algorithmic change.  This script provides a
torch, device-agnostic matrix-free REML solver (`TorchMatrixFreeREML`) and times it
(plus the variational latent-field solver) across a range of N on whatever device
is available, producing a scaling figure.

On a CUDA machine:   python gpu_benchmark.py --device cuda --max-n 50000
On CPU (this box):    python gpu_benchmark.py --device cpu

If `--device cuda` is requested but no GPU is present, it falls back to CPU with a
warning, so the script always runs.
"""
from __future__ import annotations

import argparse
import logging
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dl_greml_individual import SimConfig, Dataset, simulate_individual_data
from dl_greml_variational import VariationalGREML, VIConfig, resolve_device

torch.set_default_dtype(torch.float64)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("gpu-bench")


# =============================================================================
#  Device-aware torch matrix-free REML
# =============================================================================
def torch_cg(matvec: Callable[[torch.Tensor], torch.Tensor], B: torch.Tensor,
             tol: float = 1e-4, max_iter: int = 200,
             x0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Batched conjugate gradients for an SPD operator (columns of B solved jointly)."""
    x = torch.zeros_like(B) if x0 is None else x0.clone()
    r = B - matvec(x)
    p = r.clone()
    rs_old = (r * r).sum(0)
    bnorm = B.norm(dim=0) + 1e-30
    for _ in range(max_iter):
        Ap = matvec(p)
        alpha = rs_old / ((p * Ap).sum(0) + 1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = (r * r).sum(0)
        if torch.all(torch.sqrt(rs_new) / bnorm < tol):
            break
        p = r + (rs_new / (rs_old + 1e-30)) * p
        rs_old = rs_new
    return x


class TorchMatrixFreeREML:
    """Matrix-free stochastic REML in torch -- identical math to the numpy
    `MatrixFreeStochasticREML`, but runs on CPU or GPU."""
    name = "DL-REML (matrix-free, torch)"

    def __init__(self, n_probes: int = 16, max_iter: int = 150, lr: float = 0.05,
                 cg_tol: float = 1e-4, cg_max_iter: int = 200, device: str = "cpu",
                 seed: int = 0):
        self.n_probes, self.max_iter, self.lr = n_probes, max_iter, lr
        self.cg_tol, self.cg_max_iter = cg_tol, cg_max_iter
        self.device, self.seed = device, seed

    def fit(self, data: Dataset) -> Dict[str, float]:
        t0 = time.time()
        dev = resolve_device(self.device)
        torch.manual_seed(self.seed)
        W = torch.as_tensor(data.W, device=dev)
        X = torch.as_tensor(data.X, device=dev)
        y = torch.as_tensor(data.y, device=dev)
        N = W.shape[0]
        # residualise y on X (project out fixed effects)
        beta = torch.linalg.lstsq(X, y.unsqueeze(1)).solution
        y = (y - (X @ beta).squeeze(1))
        var_y = float(y.var())

        Z = (torch.randint(0, 2, (N, self.n_probes), device=dev,
                           dtype=torch.float64) * 2 - 1)
        warm = None

        def softplus(t):
            return torch.nn.functional.softplus(t)

        rho = torch.tensor([np.log(np.expm1(0.5 * var_y))] * 2, device=dev)
        m = torch.zeros(2, device=dev); v = torch.zeros(2, device=dev)
        b1, b2, eps = 0.9, 0.999, 1e-8
        h2_hist: List[float] = []
        prev_ma = None
        for it in range(1, self.max_iter + 1):
            sg2, se2 = softplus(rho[0]), softplus(rho[1])

            def matvec(x):                       # V x = sg2 W(W^T x) + se2 x
                return sg2 * (W @ (W.T @ x)) + se2 * x
            RHS = torch.cat([Z, y.unsqueeze(1)], dim=1)
            sol = torch_cg(matvec, RHS, self.cg_tol, self.cg_max_iter, x0=warm)
            warm = sol
            Vinv_Z, Vinv_y = sol[:, :self.n_probes], sol[:, self.n_probes]
            AZ = W @ (W.T @ Z)
            tr_Vinv = (Z * Vinv_Z).sum(0).mean()
            tr_Vinv_A = (Vinv_Z * AZ).sum(0).mean()
            A_Vinv_y = W @ (W.T @ Vinv_y)
            s_g = -0.5 * (tr_Vinv_A - (Vinv_y @ A_Vinv_y))
            s_e = -0.5 * (tr_Vinv - (Vinv_y @ Vinv_y))
            score = torch.stack([s_g, s_e])
            grad = -(score * torch.sigmoid(rho))             # ascend logL
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad * grad
            rho = rho - self.lr * (m / (1 - b1 ** it)) / (
                torch.sqrt(v / (1 - b2 ** it)) + eps)
            with torch.no_grad():
                sg2v, se2v = float(softplus(rho[0])), float(softplus(rho[1]))
                h2_hist.append(sg2v / (sg2v + se2v))
            if it >= 30:
                ma = float(np.mean(h2_hist[-12:]))
                if prev_ma is not None and abs(ma - prev_ma) < 3e-5:
                    break
                prev_ma = ma
        if dev.type == "cuda":
            torch.cuda.synchronize()
        h2 = float(np.mean(h2_hist[max(1, int(0.75 * len(h2_hist))):]))
        return {"h2": h2, "wall_time": time.time() - t0, "n_iter": len(h2_hist),
                "device": dev.type}


# =============================================================================
#  Benchmark driver
# =============================================================================
def benchmark(devices: List[str], ns: List[int], m: int = 2000,
              outdir: str = "figures") -> None:
    log.info("torch %s | CUDA available: %s", torch.__version__,
             torch.cuda.is_available())
    if torch.cuda.is_available():
        log.info("CUDA device: %s", torch.cuda.get_device_name(0))

    timings: Dict[str, List[float]] = {}
    for devname in devices:
        dev = resolve_device(devname)
        key = f"matrix-free [{dev.type}]"
        timings[key] = []
        for N in ns:
            data = simulate_individual_data(
                SimConfig(n_individuals=N, n_snps=m, h2_true=0.5, seed=1))
            res = TorchMatrixFreeREML(device=devname).fit(data)
            timings[key].append(res["wall_time"])
            log.info("  %s N=%d -> %.3fs (h2=%.3f, %d it)", key, N,
                     res["wall_time"], res["h2"], res["n_iter"])

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for key, ts in timings.items():
        ax.loglog(ns, ts, "o-", lw=2, ms=7, label=key)
    ax.set_xlabel("N (individuals)"); ax.set_ylabel("wall-clock per fit (s)")
    ax.set_title("Matrix-free DL-GREML: device-aware scaling")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(f"{outdir}/fig9_gpu_benchmark.png", dpi=130)
    plt.close(fig)
    log.info("saved %s/fig9_gpu_benchmark.png", outdir)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Device-aware DL-GREML benchmark")
    p.add_argument("--device", default="cpu",
                   help="cpu | cuda | both")
    p.add_argument("--m", type=int, default=2000)
    p.add_argument("--n-list", default="500,1000,2000,3000",
                   help="comma-separated N values")
    args = p.parse_args(argv)
    ns = [int(x) for x in args.n_list.split(",")]
    if args.device == "both":
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    else:
        devices = [args.device]
    benchmark(devices, ns, m=args.m)


if __name__ == "__main__":
    main()
