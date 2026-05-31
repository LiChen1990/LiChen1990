#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dl_greml_variational.py
=======================

The *literal* PINN version of DL-GREML: a variational / latent-field estimator.

Where `MatrixFreeStochasticREML` keeps only the two variance components as
parameters, here we go all the way and **parametrise the latent field itself** --
the per-SNP effects `u` -- exactly as a PINN parametrises the unknown PDE solution.
The loss is "physics-informed" in the same sense:

        loss = -ELBO = [ data-fit term ]  +  [ prior/KL regulariser ]
                       (the likelihood)       (the "physics": u ~ N(0, sigma_g^2 I))

Model (SNP level):   y = X b + W u + e ,   u ~ N(0, sigma_g^2 I_M),  e ~ N(0, sigma_e^2 I_N).
Mean-field posterior: q(u) = prod_j N(m_j, s_j^2).  For this linear-Gaussian model the
ELBO has a closed form (no sampling needed), all terms are O(N*M) matrix-free, and
everything is differentiable -> Adam on {m, log s, b, log sigma_g^2, log sigma_e^2}.

        ELBO = -N/2 log(2*pi*se2) - 1/(2*se2)[ ||y-Xb-Wm||^2 + sum_j s_j^2 ||W_.j||^2 ]
               - sum_j [ log(s_j/sg) + (s_j^2 + m_j^2)/(2*sg2) - 1/2 ]

Heritability falls out of the learned variance components:
        h2 = sg2 * (tr A / N) / ( sg2 * (tr A / N) + se2 ),     tr A / N = mean_i ||W_i.||^2.

This is fully **device-aware** (CPU / CUDA) and matrix-free, so it is also the
work-horse used by the GPU benchmark.

NOTE: mean-field VI underestimates posterior variance and so can mildly bias the
variance components for this conjugate model; a full/structured-covariance q would
recover exact REML.  We report the bias honestly against AI-REML.

Run:
    python dl_greml_variational.py --demo                 # vs AI-REML + figure
    python dl_greml_variational.py --device cuda --n 5000 # GPU if available
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dl_greml_individual import (SimConfig, OptConfig, Dataset,
                                 simulate_individual_data, AIREMLEstimator,
                                 EstimatorResult, set_seed)

torch.set_default_dtype(torch.float64)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("dl-greml-vi")


def resolve_device(name: str) -> torch.device:
    """Return the requested device, falling back to CPU with a warning."""
    if name.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA requested but not available -> falling back to CPU")
        return torch.device("cpu")
    return torch.device(name)


@dataclass
class VIConfig:
    max_iter: int = 1500
    lr: float = 0.02
    tol: float = 1e-7
    device: str = "cpu"
    seed: int = 0
    init_h2: float = 0.5
    rank: int = 0   # 0 = mean-field q; rank>0 = structured q = diag(d^2) + B B^T
                    # (richer posterior covariance -> less mean-field h2 bias)


class VariationalGREML:
    """Mean-field variational latent-field estimator (the literal PINN)."""
    name = "DL-REML (variational / PINN)"

    def __init__(self, cfg: VIConfig):
        self.cfg = cfg

    def fit(self, data: Dataset) -> EstimatorResult:
        t0 = time.time()
        set_seed(self.cfg.seed)
        dev = resolve_device(self.cfg.device)
        W = torch.as_tensor(data.W, device=dev)
        y = torch.as_tensor(data.y, device=dev)
        X = torch.as_tensor(data.X, device=dev)
        N, M = W.shape
        var_y = float(np.var(data.y))

        colSS = (W * W).sum(0)                 # ||W_.j||^2   (M,)
        trA_over_N = float((W * W).sum() / N)  # mean_i A_ii = tr(A)/N

        # ---- variational + model parameters (all on device, autograd) ----
        # posterior q(u) = N(m, Sigma),  Sigma = diag(d^2) + B B^T   (rank-k factor).
        # k=0 -> mean-field; larger k captures the data-induced correlations among
        # SNP effects and shrinks the well-known mean-field heritability bias.
        k = int(self.cfg.rank)
        m = torch.zeros(M, device=dev, requires_grad=True)              # q means
        log_d = torch.full((M,), -2.0, device=dev, requires_grad=True)  # q log-std (diag)
        B = (0.01 * torch.randn(M, k, device=dev)).requires_grad_(True) if k > 0 \
            else None
        beta = torch.zeros(X.shape[1], device=dev, requires_grad=True)  # fixed eff.
        log_sg2 = torch.tensor(np.log(self.cfg.init_h2 * var_y / trA_over_N),
                               device=dev, requires_grad=True)
        log_se2 = torch.tensor(np.log((1 - self.cfg.init_h2) * var_y),
                               device=dev, requires_grad=True)
        params = [m, log_d, beta, log_sg2, log_se2] + ([B] if k > 0 else [])
        opt = torch.optim.Adam(params, lr=self.cfg.lr)
        eye_k = torch.eye(k, device=dev) if k > 0 else None

        hist: Dict[str, List[float]] = {"h2": [], "elbo": []}
        prev = None
        n_iter = 0
        two_pi = 2.0 * np.pi
        for it in range(self.cfg.max_iter):
            n_iter = it + 1
            opt.zero_grad()
            sg2 = torch.exp(log_sg2)
            se2 = torch.exp(log_se2)
            D = torch.exp(2.0 * log_d)                        # diag of Sigma  (M,)
            resid = y - X @ beta - W @ m                      # O(N*M)
            # E_q ||y - Xb - Wu||^2 = ||resid||^2 + tr(W Sigma W^T)
            tr_WSWt = (D * colSS).sum()
            tr_Sigma = D.sum()
            m_sq = m @ m
            if k > 0:
                WB = W @ B                                    # (N,k)  O(N*M*k)
                tr_WSWt = tr_WSWt + (WB * WB).sum()
                tr_Sigma = tr_Sigma + (B * B).sum()
                # logdet(Sigma) = sum log D + logdet(I_k + B^T diag(1/D) B)
                BtDinvB = B.T @ (B / D.unsqueeze(1))          # (k,k)  O(M*k^2)
                logdet_Sigma = torch.log(D).sum() + torch.logdet(eye_k + BtDinvB)
            else:
                logdet_Sigma = torch.log(D).sum()
            data_sq = (resid @ resid) + tr_WSWt
            recon = -0.5 * N * torch.log(two_pi * se2) - data_sq / (2.0 * se2)
            # KL(N(m,Sigma) || N(0, sg2 I)) = 1/2[ tr(Sigma)/sg2 + ||m||^2/sg2
            #                                       - M + M log sg2 - logdet(Sigma) ]
            kl = 0.5 * (tr_Sigma / sg2 + m_sq / sg2 - M + M * log_sg2 - logdet_Sigma)
            elbo = recon - kl
            loss = -elbo
            loss.backward()
            opt.step()

            with torch.no_grad():
                sg2v, se2v = float(torch.exp(log_sg2)), float(torch.exp(log_se2))
                h2 = sg2v * trA_over_N / (sg2v * trA_over_N + se2v)
                hist["h2"].append(h2)
                hist["elbo"].append(float(elbo))
            if prev is not None and abs(prev - loss.item()) < self.cfg.tol * (
                    1 + abs(prev)):
                break
            prev = loss.item()

        with torch.no_grad():
            sg2v, se2v = float(torch.exp(log_sg2)), float(torch.exp(log_se2))
        h2 = sg2v * trA_over_N / (sg2v * trA_over_N + se2v)
        return EstimatorResult(
            name=f"{self.name} [{dev.type}, rank={k}]", h2=h2,
            sigma_g2=sg2v * trA_over_N, sigma_e2=se2v,
            n_iter=n_iter, wall_time=time.time() - t0, history=hist)


# =============================================================================
#  Demo / figure
# =============================================================================
def run_demo(sim: SimConfig, vicfg: VIConfig, ranks=(0, 32, 128, 256),
             outdir: str = "figures") -> None:
    """Latent-field PINN demo: ELBO training curve + the key scientific result that
    enriching the posterior (rank k) shrinks the mean-field heritability bias toward
    the exact AI-REML answer."""
    log.info("=== VARIATIONAL (PINN) DEMO: N=%d M=%d true h2=%.2f device=%s ===",
             sim.n_individuals, sim.n_snps, sim.h2_true, vicfg.device)
    data = simulate_individual_data(sim)
    ai = AIREMLEstimator().fit(data)
    log.info(ai.summary(sim.h2_true))

    results = {}
    for k in ranks:
        r = VariationalGREML(VIConfig(**{**vicfg.__dict__, "rank": k})).fit(data)
        results[k] = r
        log.info(r.summary(sim.h2_true))

    best = results[max(ranks)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    # (a) ELBO ascent (training process)
    axes[0].plot(best.history["elbo"], color="tab:purple")
    axes[0].set_xlabel("iteration"); axes[0].set_ylabel("ELBO")
    axes[0].set_title(f"Latent-field training (ELBO ascent, rank={max(ranks)})")
    axes[0].grid(alpha=0.3)
    # (b) h2 trajectories per rank
    cmap = plt.cm.viridis(np.linspace(0.15, 0.85, len(ranks)))
    for c, k in zip(cmap, ranks):
        axes[1].plot(results[k].history["h2"], color=c, label=f"rank={k}")
    axes[1].axhline(ai.h2, color="tab:blue", ls="-.", lw=2, label=f"AI-REML={ai.h2:.3f}")
    axes[1].axhline(sim.h2_true, color="k", ls="--", label=f"true={sim.h2_true}")
    axes[1].set_xlabel("iteration"); axes[1].set_ylabel("h2")
    axes[1].set_title("h2 convergence by posterior rank")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    # (c) the headline: bias shrinks with rank -> approaches REML
    h2s = [results[k].h2 for k in ranks]
    axes[2].plot(ranks, h2s, "o-", color="tab:purple", lw=2, ms=8,
                 label="variational (PINN)")
    axes[2].axhline(ai.h2, color="tab:blue", ls="-.", lw=2, label=f"AI-REML={ai.h2:.3f}")
    axes[2].axhline(sim.h2_true, color="k", ls="--", label=f"true={sim.h2_true}")
    axes[2].set_xlabel("posterior rank k (0 = mean-field)")
    axes[2].set_ylabel("h2 estimate")
    axes[2].set_title("Mean-field bias shrinks as the field's\nposterior gets richer")
    axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{outdir}/fig8_variational_pinn.png", dpi=130)
    plt.close(fig)
    log.info("saved %s/fig8_variational_pinn.png", outdir)
    print("\n--- Variational latent-field (PINN) vs AI-REML ---")
    print("   " + ai.summary(sim.h2_true))
    for k in ranks:
        print("   " + results[k].summary(sim.h2_true))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Variational latent-field DL-GREML (PINN)")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--m", type=int, default=1200)
    p.add_argument("--h2", type=float, default=0.5)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--demo", action="store_true")
    args = p.parse_args(argv)
    sim = SimConfig(n_individuals=args.n, n_snps=args.m, h2_true=args.h2,
                    seed=args.seed)
    vicfg = VIConfig(device=args.device, seed=args.seed)
    run_demo(sim, vicfg)


if __name__ == "__main__":
    main()
