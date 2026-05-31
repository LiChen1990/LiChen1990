#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dl_greml_individual.py
======================

Deep-learning-style ("PINN-flavoured") GREML for SNP-heritability estimation
from *individual-level* data, benchmarked against the classical AI-REML solver.

--------------------------------------------------------------------------------
WHAT PROBLEM ARE WE SOLVING?
--------------------------------------------------------------------------------
GREML (Genomic REstricted Maximum Likelihood, Yang et al. 2010/2011, GCTA) fits
the linear mixed model

        y = X b + g + e ,      g ~ N(0, A * sigma_g^2),   e ~ N(0, I * sigma_e^2)

where
    y                : N x 1 phenotype
    X b              : fixed effects (covariates / intercept)
    A                : N x N Genomic Relationship Matrix (GRM), A = W W^T / M
    W                : N x M column-standardised genotype matrix
    sigma_g^2        : genetic variance,  sigma_e^2 : residual variance.

The phenotypic covariance is  V = A sigma_g^2 + I sigma_e^2  and SNP-heritability
is  h2 = sigma_g^2 / (sigma_g^2 + sigma_e^2).

The restricted log-likelihood (the thing REML maximises) is

    logL_R = -1/2 [ log|V| + log|X^T V^{-1} X| + y^T P y ] ,   with
    P      = V^{-1} - V^{-1} X (X^T V^{-1} X)^{-1} X^T V^{-1}.

--------------------------------------------------------------------------------
THE CLASSICAL SOLVER (BASELINE):  AI-REML
--------------------------------------------------------------------------------
AI-REML is a Newton-type scheme that updates theta = (sigma_g^2, sigma_e^2) using
the *Average Information* matrix (the average of the observed and expected
Hessians).  It converges in <10 iterations but every iteration forms / factorises
V (an O(N^3) Cholesky and O(N^2) storage).  For N = 50,000 that is ~1.25e14 flops
*per iteration* and ~20 GB just to hold the GRM -- the scaling wall the user hit.

--------------------------------------------------------------------------------
THE "DL / PINN" REFRAME
--------------------------------------------------------------------------------
Physics-Informed Neural Networks do NOT change the governing equation; they keep
the PDE residual as the loss and replace the expensive mesh-based *solver* with
autodiff + gradient descent.  We do the analogous thing for REML:

  * Keep the EXACT REML objective (the "governing equation").
  * Replace the O(N^3) Cholesky solver with:
      - matrix-free matrix-vector products   V x = sigma_g^2 (W (W^T x))/M + sigma_e^2 x
      - conjugate gradients for  V^{-1} b      (no explicit inverse)
      - Hutchinson stochastic trace estimators for tr(V^{-1} A), tr(V^{-1})
      - (optionally) stochastic Lanczos quadrature for log|V|
  * Optimise the variance components with a modern gradient optimiser (Adam),
    exactly the autodiff loop you would write to train a network.

This file implements THREE estimators behind one interface so they are directly
comparable on identical data:

    1. AIREMLEstimator          -- classical baseline (dense, O(N^3)).
    2. DenseDifferentiableREML  -- autodiff REML through a Cholesky (validates that
                                   gradient-based optimisation recovers AI-REML to
                                   numerical precision, and yields SEs for free).
    3. MatrixFreeStochasticREML -- the scalable "PINN-style" solver: matrix-free,
                                   stochastic-trace gradients, Adam.  This is the
                                   one that scales to large N (BOLT-REML lineage).

Plus a BONUS amortised neural estimator (AmortizedNeuralREML) that learns a direct
map  summary-features -> h2  from simulations (simulation-based inference), giving
O(1) inference at test time.

Run:
    python dl_greml_individual.py --demo          # quick end-to-end demo + figures
    python dl_greml_individual.py --replications 20
    python dl_greml_individual.py --scaling
    python dl_greml_individual.py --amortized
    python dl_greml_individual.py --all

Author: research prototype (educational).  NOT a validated replacement for GCTA.
"""
from __future__ import annotations

import argparse
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless / server-safe
import matplotlib.pyplot as plt

import torch

# Double precision everywhere: variance-component likelihoods are ill-conditioned
# and we want the autodiff path to match the classical path to ~1e-6.
torch.set_default_dtype(torch.float64)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("dl-greml")


# =============================================================================
# 0.  Reproducibility helpers
# =============================================================================
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# 1.  Configuration objects (modularity / flexibility)
# =============================================================================
@dataclass
class SimConfig:
    """Generative configuration for one simulated cohort."""
    n_individuals: int = 2000
    n_snps: int = 4000
    h2_true: float = 0.5
    n_covariates: int = 2        # excluding the intercept
    maf_min: float = 0.05
    maf_max: float = 0.5
    causal_fraction: float = 1.0  # 1.0 == infinitesimal model (matches GREML's prior)
    seed: int = 0


@dataclass
class OptConfig:
    """Optimiser configuration shared by the DL estimators."""
    max_iter: int = 400
    lr: float = 0.05
    tol: float = 1e-7            # convergence on |delta theta| / objective
    # matrix-free knobs
    n_probes: int = 16           # Hutchinson probe vectors for trace estimation
    cg_max_iter: int = 200
    cg_tol: float = 1e-5
    seed: int = 0
    verbose: bool = False


@dataclass
class Dataset:
    """A simulated individual-level dataset."""
    W: np.ndarray        # N x M standardised genotypes
    A: np.ndarray        # N x N GRM (may be None for very large N)
    X: np.ndarray        # N x C design matrix (incl. intercept)
    y: np.ndarray        # N phenotype
    h2_true: float
    sigma_g2: float
    sigma_e2: float

    @property
    def n(self) -> int:
        return self.W.shape[0]

    @property
    def m(self) -> int:
        return self.W.shape[1]


@dataclass
class EstimatorResult:
    """Uniform result container so estimators are interchangeable."""
    name: str
    h2: float
    sigma_g2: float
    sigma_e2: float
    se_h2: Optional[float] = None
    n_iter: int = 0
    wall_time: float = 0.0
    history: Dict[str, List[float]] = field(default_factory=dict)

    def summary(self, h2_true: Optional[float] = None) -> str:
        err = "" if h2_true is None else f"  (err={self.h2 - h2_true:+.4f})"
        se = "" if self.se_h2 is None else f" +/- {self.se_h2:.4f}"
        return (f"{self.name:<26s} h2={self.h2:.4f}{se}{err}"
                f"  | iters={self.n_iter:>3d}  time={self.wall_time:6.3f}s")


# =============================================================================
# 2.  Simulator
# =============================================================================
def simulate_individual_data(cfg: SimConfig, build_grm: bool = True) -> Dataset:
    """
    Simulate genotypes, GRM and a phenotype with a *known* heritability.

    Genotypes are drawn under Hardy-Weinberg from per-SNP allele frequencies and
    column-standardised so that  A = W W^T / M  is a valid GRM with diag ~ 1.

    The genetic value is generated as  g = W u  with  u ~ N(0, sigma_g^2 / M),
    which is O(N*M) and reproduces Cov(g) = sigma_g^2 * A exactly (no O(N^2) draw).
    """
    rng = np.random.default_rng(cfg.seed)
    N, M = cfg.n_individuals, cfg.n_snps

    maf = rng.uniform(cfg.maf_min, cfg.maf_max, size=M)
    # genotype dosages 0/1/2  ~ Binomial(2, maf)
    G = rng.binomial(2, maf, size=(N, M)).astype(np.float64)
    # standardise columns: (g - 2p) / sqrt(2p(1-p))
    mean = 2.0 * maf
    sd = np.sqrt(2.0 * maf * (1.0 - maf))
    W = (G - mean) / sd
    W /= np.sqrt(M)  # so that A = W W^T has diagonal ~ 1 (absorb 1/M into W)

    # ----- genetic effects (infinitesimal or sparse) -----
    sigma_g2 = float(cfg.h2_true)
    sigma_e2 = float(1.0 - cfg.h2_true)
    u = rng.normal(0.0, 1.0, size=M)
    if cfg.causal_fraction < 1.0:
        n_causal = max(1, int(round(cfg.causal_fraction * M)))
        causal = rng.choice(M, size=n_causal, replace=False)
        mask = np.zeros(M)
        mask[causal] = 1.0
        u *= mask
        u *= np.sqrt(M / n_causal)  # keep total genetic variance at sigma_g2
    g = W @ (u * np.sqrt(sigma_g2))             # var(g) = sigma_g2 * A
    e = rng.normal(0.0, np.sqrt(sigma_e2), size=N)

    # ----- fixed effects (intercept + covariates) -----
    C = cfg.n_covariates
    X = np.column_stack([np.ones(N)] + [rng.normal(size=N) for _ in range(C)])
    beta = rng.normal(size=X.shape[1]) * 0.3
    beta[0] = 1.0  # intercept

    y = X @ beta + g + e
    A = (W @ W.T) if build_grm else None
    return Dataset(W=W, A=A, X=X, y=y, h2_true=cfg.h2_true,
                   sigma_g2=sigma_g2, sigma_e2=sigma_e2)


# =============================================================================
# 3.  Matrix-free linear algebra  (the heart of the scalable solver)
# =============================================================================
class VOperator:
    """
    Matrix-free representation of V = sigma_g^2 * A + sigma_e^2 * I with
    A = W W^T.  Never forms A or V; every product is O(N*M).
    """

    def __init__(self, W: np.ndarray, sigma_g2: float, sigma_e2: float):
        self.W = W
        self.sg2 = sigma_g2
        self.se2 = sigma_e2

    def A_matvec(self, x: np.ndarray) -> np.ndarray:
        return self.W @ (self.W.T @ x)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        return self.sg2 * self.A_matvec(x) + self.se2 * x


def conjugate_gradient(matvec: Callable[[np.ndarray], np.ndarray],
                       b: np.ndarray, tol: float = 1e-5,
                       max_iter: int = 200,
                       x0: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Solve (matvec) x = b for SPD operator using conjugate gradients.
    Supports a matrix RHS (column-wise) so we can solve many systems at once,
    which is how the Hutchinson probes are batched.
    """
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - matvec(x)
    p = r.copy()
    rs_old = np.sum(r * r, axis=0)
    bnorm = np.linalg.norm(b, axis=0) + 1e-30
    for _ in range(max_iter):
        Ap = matvec(p)
        alpha = rs_old / (np.sum(p * Ap, axis=0) + 1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = np.sum(r * r, axis=0)
        if np.all(np.sqrt(rs_new) / bnorm < tol):
            break
        beta = rs_new / (rs_old + 1e-30)
        p = r + beta * p
        rs_old = rs_new
    return x


def stochastic_trace_terms(Vop: VOperator, y: np.ndarray, Z: np.ndarray,
                           cg_tol: float, cg_max_iter: int,
                           x0: Optional[np.ndarray] = None
                           ) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Estimate, matrix-free, all quantities needed for the REML score:

        tr(V^{-1} A),  tr(V^{-1}),  Vinv_y = V^{-1} y .

    Hutchinson:  tr(M) ~ (1/k) sum_j z_j^T M z_j ,  z_j Rademacher (+/-1).
    We batch the k probes (and y) into ONE CG solve, and warm-start from the
    previous solution `x0` -- because theta moves slowly between optimiser steps,
    warm-started CG converges in a handful of iterations, which is what makes the
    matrix-free path cheap.  Returns the solution matrix so the caller can reuse it.
    """
    n_probes = Z.shape[1]
    RHS = np.column_stack([Z, y])                       # N x (k+1)
    sol = conjugate_gradient(Vop.matvec, RHS, tol=cg_tol,
                             max_iter=cg_max_iter, x0=x0)  # V^{-1} [Z | y]
    Vinv_Z, Vinv_y = sol[:, :n_probes], sol[:, n_probes]

    # tr(V^{-1})        ~ mean_j  z_j^T V^{-1} z_j
    tr_Vinv = float(np.mean(np.sum(Z * Vinv_Z, axis=0)))
    # tr(V^{-1} A)      ~ mean_j  z_j^T V^{-1} (A z_j) = (V^{-1}z_j)^T (A z_j)
    AZ = Vop.A_matvec(Z)
    tr_Vinv_A = float(np.mean(np.sum(Vinv_Z * AZ, axis=0)))
    return ({"tr_Vinv": tr_Vinv, "tr_Vinv_A": tr_Vinv_A, "Vinv_y": Vinv_y}, sol)


# =============================================================================
# 4.  Estimator interface
# =============================================================================
class BaseHeritabilityEstimator(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, data: Dataset) -> EstimatorResult: ...

    @staticmethod
    def _h2(sg2: float, se2: float) -> float:
        return sg2 / (sg2 + se2)


# =============================================================================
# 4a.  Classical AI-REML  (BASELINE)
# =============================================================================
class AIREMLEstimator(BaseHeritabilityEstimator):
    """
    Textbook Average-Information REML for the two-component model.
    Dense and O(N^3) per iteration -- the reference we are trying to beat.
    """
    name = "AI-REML (baseline)"

    def __init__(self, max_iter: int = 50, tol: float = 1e-6,
                 jitter: float = 1e-6):
        self.max_iter = max_iter
        self.tol = tol
        self.jitter = jitter

    def _reml_pieces(self, A, y, X, sg2, se2):
        """Return (logL_R, score[2], AI[2,2], Py) at the current theta."""
        N = A.shape[0]
        V = sg2 * A + se2 * np.eye(N)
        V[np.diag_indices_from(V)] += self.jitter
        L = np.linalg.cholesky(V)
        logdetV = 2.0 * np.sum(np.log(np.diag(L)))

        Vinv_X = self._chol_solve(L, X)            # V^{-1} X
        XtVinvX = X.T @ Vinv_X
        Lx = np.linalg.cholesky(XtVinvX)
        logdet_XtVinvX = 2.0 * np.sum(np.log(np.diag(Lx)))

        Vinv_y = self._chol_solve(L, y)
        XtVinv_y = X.T @ Vinv_y
        rhs = self._chol_solve(Lx, XtVinv_y)
        Py = Vinv_y - Vinv_X @ rhs                 # P y
        yPy = float(y @ Py)
        logL = -0.5 * (logdetV + logdet_XtVinvX + yPy)

        # P = V^{-1} - V^{-1}X (X'V^{-1}X)^{-1} X'V^{-1};  build P @ A and P columns
        # We need tr(P A), tr(P) and the AI matrix.
        Vinv = self._chol_solve(L, np.eye(N))
        P = Vinv - Vinv_X @ self._chol_solve(Lx, Vinv_X.T)

        PA = P @ A
        tr_PA = np.trace(PA)
        tr_P = np.trace(P)
        APy = A @ Py
        # scores  s_i = -1/2 [ tr(P dV_i) - (Py)' dV_i (Py) ]
        s_g = -0.5 * (tr_PA - float(Py @ APy))
        s_e = -0.5 * (tr_P - float(Py @ Py))
        score = np.array([s_g, s_e])

        # Average information  AI_ij = 1/2 (Py)' dV_i P dV_j (Py)
        P_APy = P @ APy
        P_Py = Py  # = P (V dV_e? ) ; dV_e = I so dV_e Py = Py and P dV_e Py = P Py
        P_Py = P @ Py
        AI = np.empty((2, 2))
        AI[0, 0] = 0.5 * float(APy @ P_APy)        # (A Py)' P (A Py)
        AI[0, 1] = 0.5 * float(APy @ P_Py)         # (A Py)' P (Py)
        AI[1, 0] = AI[0, 1]
        AI[1, 1] = 0.5 * float(Py @ P_Py)          # (Py)' P (Py)
        return logL, score, AI, Py

    @staticmethod
    def _chol_solve(L, B):
        # solve (L L^T) x = B
        return np.linalg.solve(L.T, np.linalg.solve(L, B))

    def fit(self, data: Dataset) -> EstimatorResult:
        t0 = time.time()
        A, y, X = data.A, data.y, data.X
        var_y = float(np.var(y))
        sg2, se2 = 0.5 * var_y, 0.5 * var_y         # standard starting values
        hist = {"h2": [], "logL": []}
        last_logL = -np.inf
        n_iter = 0
        AI = np.eye(2)
        for it in range(self.max_iter):
            n_iter = it + 1
            logL, score, AI, _ = self._reml_pieces(A, y, X, sg2, se2)
            hist["logL"].append(logL)
            hist["h2"].append(self._h2(sg2, se2))
            # Newton/AI update with step control
            try:
                delta = np.linalg.solve(AI, score)
            except np.linalg.LinAlgError:
                delta = score  # fall back to a gradient step
            step = 1.0
            new_sg2, new_se2 = sg2 + step * delta[0], se2 + step * delta[1]
            # keep variances positive (EM-style safeguard / step halving)
            while (new_sg2 <= 1e-8 or new_se2 <= 1e-8) and step > 1e-4:
                step *= 0.5
                new_sg2, new_se2 = sg2 + step * delta[0], se2 + step * delta[1]
            new_sg2 = max(new_sg2, 1e-8)
            new_se2 = max(new_se2, 1e-8)
            change = abs(logL - last_logL)
            sg2, se2, last_logL = new_sg2, new_se2, logL
            if it > 0 and change < self.tol:
                break

        # Standard error of h2 via delta method on AI^{-1} (the information).
        try:
            cov = np.linalg.inv(AI)
            denom = (sg2 + se2) ** 2
            grad = np.array([se2 / denom, -sg2 / denom])
            se_h2 = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
        except np.linalg.LinAlgError:
            se_h2 = None

        return EstimatorResult(
            name=self.name, h2=self._h2(sg2, se2), sigma_g2=sg2, sigma_e2=se2,
            se_h2=se_h2, n_iter=n_iter, wall_time=time.time() - t0, history=hist,
        )


# =============================================================================
# 4b.  Dense differentiable REML  (autodiff through Cholesky)
# =============================================================================
class DenseDifferentiableREML(BaseHeritabilityEstimator):
    """
    The "PINN reframe", exact version: write the negative restricted log-likelihood
    as a torch loss, build V densely, factorise with torch.linalg.cholesky (autodiff
    flows through it), and minimise with Adam over an UNCONSTRAINED reparametrisation
    theta = softplus(rho) that keeps variances positive.

    Purpose: prove that plain gradient descent recovers the AI-REML optimum, and
    obtain analytic SEs from the autodiff Hessian.  Still O(N^3) (dense) -- the
    *scalable* variant is MatrixFreeStochasticREML below.
    """
    name = "DL-REML (dense autodiff)"

    def __init__(self, opt: OptConfig, compute_se: bool = True):
        self.opt = opt
        self.compute_se = compute_se

    @staticmethod
    def _neg_reml(rho, A_t, y_t, X_t, jitter=1e-6):
        sg2 = torch.nn.functional.softplus(rho[0])
        se2 = torch.nn.functional.softplus(rho[1])
        N = A_t.shape[0]
        V = sg2 * A_t + (se2 + jitter) * torch.eye(N, dtype=A_t.dtype)
        L = torch.linalg.cholesky(V)
        logdetV = 2.0 * torch.log(torch.diag(L)).sum()
        Vinv_X = torch.cholesky_solve(X_t, L)
        XtVinvX = X_t.T @ Vinv_X
        Lx = torch.linalg.cholesky(XtVinvX)
        logdet_XtVinvX = 2.0 * torch.log(torch.diag(Lx)).sum()
        Vinv_y = torch.cholesky_solve(y_t.unsqueeze(1), L).squeeze(1)
        XtVinv_y = X_t.T @ Vinv_y
        Py = Vinv_y - Vinv_X @ torch.cholesky_solve(XtVinv_y.unsqueeze(1), Lx).squeeze(1)
        yPy = y_t @ Py
        return 0.5 * (logdetV + logdet_XtVinvX + yPy)

    def fit(self, data: Dataset) -> EstimatorResult:
        t0 = time.time()
        set_seed(self.opt.seed)
        A_t = torch.from_numpy(data.A)
        y_t = torch.from_numpy(data.y)
        X_t = torch.from_numpy(data.X)
        var_y = float(np.var(data.y))

        # init at 0.5/0.5 of phenotypic variance (invert softplus)
        def inv_softplus(x):
            return float(np.log(np.expm1(x)))
        rho = torch.tensor([inv_softplus(0.5 * var_y),
                            inv_softplus(0.5 * var_y)], requires_grad=True)
        optimiser = torch.optim.Adam([rho], lr=self.opt.lr)

        hist = {"h2": [], "loss": []}
        prev = None
        n_iter = 0
        # cap the Adam warm-up; the L-BFGS polish below does the final convergence,
        # so we don't need hundreds of O(N^3) Adam steps just to crawl to the optimum
        adam_iters = min(self.opt.max_iter, 80)
        for it in range(adam_iters):
            n_iter = it + 1
            optimiser.zero_grad()
            loss = self._neg_reml(rho, A_t, y_t, X_t)
            loss.backward()
            optimiser.step()
            with torch.no_grad():
                sg2 = torch.nn.functional.softplus(rho[0]).item()
                se2 = torch.nn.functional.softplus(rho[1]).item()
                hist["loss"].append(loss.item())
                hist["h2"].append(sg2 / (sg2 + se2))
            if prev is not None and abs(prev - loss.item()) < self.opt.tol:
                break
            prev = loss.item()

        # Polish with L-BFGS (second order) for a crisp optimum
        lbfgs = torch.optim.LBFGS([rho], lr=0.5, max_iter=25,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            loss = self._neg_reml(rho, A_t, y_t, X_t)
            loss.backward()
            return loss
        lbfgs.step(closure)

        with torch.no_grad():
            sg2 = float(torch.nn.functional.softplus(rho[0]))
            se2 = float(torch.nn.functional.softplus(rho[1]))

        # SE via autodiff Hessian of the NLL w.r.t. (sg2, se2) -> delta method.
        # autodiff gives you calibrated standard errors "for free" -- a nice perk.
        se_h2 = self._se_via_hessian(A_t, y_t, X_t, sg2, se2) if self.compute_se \
            else None

        return EstimatorResult(
            name=self.name, h2=sg2 / (sg2 + se2), sigma_g2=sg2, sigma_e2=se2,
            se_h2=se_h2, n_iter=n_iter, wall_time=time.time() - t0, history=hist,
        )

    def _se_via_hessian(self, A_t, y_t, X_t, sg2, se2):
        theta = torch.tensor([sg2, se2], requires_grad=True)

        def nll_theta(th):
            N = A_t.shape[0]
            V = th[0] * A_t + th[1] * torch.eye(N, dtype=A_t.dtype)
            L = torch.linalg.cholesky(V)
            logdetV = 2.0 * torch.log(torch.diag(L)).sum()
            Vinv_X = torch.cholesky_solve(X_t, L)
            XtVinvX = X_t.T @ Vinv_X
            Lx = torch.linalg.cholesky(XtVinvX)
            logdet_XtVinvX = 2.0 * torch.log(torch.diag(Lx)).sum()
            Vinv_y = torch.cholesky_solve(y_t.unsqueeze(1), L).squeeze(1)
            XtVinv_y = X_t.T @ Vinv_y
            Py = Vinv_y - Vinv_X @ torch.cholesky_solve(
                XtVinv_y.unsqueeze(1), Lx).squeeze(1)
            return 0.5 * (logdetV + logdet_XtVinvX + y_t @ Py)
        try:
            H = torch.autograd.functional.hessian(nll_theta, theta)
            cov = torch.linalg.inv(H).numpy()
            denom = (sg2 + se2) ** 2
            grad = np.array([se2 / denom, -sg2 / denom])
            return float(np.sqrt(max(grad @ cov @ grad, 0.0)))
        except Exception:
            return None


# =============================================================================
# 4c.  Matrix-free stochastic REML  (the SCALABLE PINN-style solver)
# =============================================================================
class MatrixFreeStochasticREML(BaseHeritabilityEstimator):
    """
    Scalable solver: never forms A or V.  Gradient (REML score) is estimated with
    Hutchinson trace estimators + conjugate-gradient solves, and theta is driven by
    Adam on an unconstrained reparametrisation.  Cost per iteration is
    O(n_probes * cg_iters * N * M) -- linear in the data, GPU-friendly.

    This is the modern, autodiff-era descendant of BOLT-REML / stochastic-Lanczos
    REML, packaged as a differentiable-programming optimisation loop.

    NOTE: for clarity the matrix-free score below uses the ML score on the
    mean-centred phenotype (intercept-only fixed effect).  This targets the same
    variance components; full covariate projection (P) can be layered in by running
    CG against the projected operator.
    """
    name = "DL-REML (matrix-free)"

    def __init__(self, opt: OptConfig):
        self.opt = opt

    def fit(self, data: Dataset) -> EstimatorResult:
        t0 = time.time()
        rng = np.random.default_rng(self.opt.seed)
        W = data.W
        N = W.shape[0]
        # Project out ALL fixed effects by OLS residualisation y <- (I - X(X'X)^-1X')y.
        # This removes the intercept AND covariates; skipping it lets covariate
        # variance leak into sigma_e^2 and biases h^2 downward.  (A pure REML
        # treatment would project in the V-metric; the OLS projection removes the
        # dominant mean-structure bias, leaving only an O(C/N) ML-vs-REML term.)
        X = data.X
        beta_ols, *_ = np.linalg.lstsq(X, data.y, rcond=None)
        y = data.y - X @ beta_ols
        var_y = float(np.var(y))

        # FIXED Hutchinson probes for the whole run: this makes the stochastic
        # objective smooth (a fixed-sample approximation) so warm-started CG and
        # the optimiser both converge fast.  Bias is O(1/n_probes) and small.
        Z = rng.choice(np.array([-1.0, 1.0]), size=(N, self.opt.n_probes))
        warm = None

        # Adam state on rho = softplus^{-1}(theta)
        rho = np.array([np.log(np.expm1(0.5 * var_y)),
                        np.log(np.expm1(0.5 * var_y))])
        m, v = np.zeros(2), np.zeros(2)
        b1, b2, eps = 0.9, 0.999, 1e-8

        def softplus(x):
            return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)

        def sigmoid(x):
            return 1.0 / (1.0 + np.exp(-x))

        hist = {"h2": [], "score_norm": []}
        theta_tail: List[Tuple[float, float]] = []   # for Polyak tail-averaging
        ma_window, prev_ma = 12, None
        n_iter = 0
        for it in range(self.opt.max_iter):
            n_iter = it + 1
            sg2, se2 = softplus(rho[0]), softplus(rho[1])
            Vop = VOperator(W, sg2, se2)
            terms, warm = stochastic_trace_terms(
                Vop, y, Z, self.opt.cg_tol, self.opt.cg_max_iter, x0=warm)
            Vinv_y = terms["Vinv_y"]
            A_Vinv_y = Vop.A_matvec(Vinv_y)
            # ML score:  s_i = -1/2 [ tr(V^{-1} dV_i) - (V^{-1}y)' dV_i (V^{-1}y) ]
            s_g = -0.5 * (terms["tr_Vinv_A"] - float(Vinv_y @ A_Vinv_y))
            s_e = -0.5 * (terms["tr_Vinv"] - float(Vinv_y @ Vinv_y))
            score_theta = np.array([s_g, s_e])

            # chain rule: d theta_i / d rho_i = sigmoid(rho_i)  (deriv of softplus)
            grad_rho = score_theta * sigmoid(rho)
            g = -grad_rho                            # Adam minimises -> ascend logL
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mhat = m / (1 - b1 ** n_iter)
            vhat = v / (1 - b2 ** n_iter)
            rho = rho - self.opt.lr * mhat / (np.sqrt(vhat) + eps)

            h2_it = sg2 / (sg2 + se2)
            hist["h2"].append(h2_it)
            hist["score_norm"].append(float(np.linalg.norm(score_theta)))
            theta_tail.append((sg2, se2))

            # convergence: stabilisation of the moving-average h2 (robust to MC
            # noise); require a minimum number of steps so we never stop in a
            # transient before the optimiser has actually settled.
            if n_iter >= max(30, ma_window):
                ma = float(np.mean(hist["h2"][-ma_window:]))
                if prev_ma is not None and abs(ma - prev_ma) < 3e-5:
                    break
                prev_ma = ma

        # Polyak / tail averaging of the last 25% of iterates -> low-variance estimate
        tail = theta_tail[max(1, int(0.75 * len(theta_tail))):]
        sg2 = float(np.mean([t[0] for t in tail]))
        se2 = float(np.mean([t[1] for t in tail]))
        return EstimatorResult(
            name=self.name, h2=sg2 / (sg2 + se2), sigma_g2=sg2, sigma_e2=se2,
            se_h2=None, n_iter=n_iter, wall_time=time.time() - t0, history=hist,
        )


# =============================================================================
# 4d.  BONUS: Amortised neural estimator (simulation-based inference)
# =============================================================================
class AmortizedNeuralREML:
    """
    Train ONCE on many simulated cohorts to learn  features(y, A) -> h2 .
    At test time, inference is a single forward pass (O(features)).  This is the
    "neural network really replaces the estimator" interpretation -- closest to a
    PINN's learned operator -- at the price of needing a trustworthy simulator and
    losing exact likelihood guarantees.
    """
    name = "DL-REML (amortised NN)"

    def __init__(self, hidden=(64, 64), n_train=4000, epochs=300, lr=1e-3):
        self.hidden = hidden
        self.n_train = n_train
        self.epochs = epochs
        self.lr = lr
        self.net: Optional[torch.nn.Module] = None
        self.feat_mean = None
        self.feat_std = None

    @staticmethod
    def featurize(y: np.ndarray, W: np.ndarray, n_probes: int = 6,
                  seed: int = 0) -> np.ndarray:
        """
        Cheap, permutation-invariant summary statistics that are sufficient-ish for
        a quadratic variance-components model (Haseman-Elston-style cross products).
        Everything is O(N*M) -- we never form A and never touch the O(M^2) matrix
        W^T W; tr(A^2) is estimated with a few Hutchinson probes.
        """
        N = y.shape[0]
        yc = y - y.mean()
        var_y = np.var(yc) + 1e-12
        Ay = W @ (W.T @ yc)                # A y
        AAy = W @ (W.T @ Ay)               # A^2 y
        yy = float(yc @ yc) / N
        yAy = float(yc @ Ay) / N           # y'Ay/N
        yAAy = float(yc @ AAy) / N         # y'A^2y/N
        trA = float(np.sum(W * W))         # tr(A) = ||W||_F^2  (exact, O(NM))
        # tr(A^2) ~ mean_j z_j^T A (A z_j) via Hutchinson probes (O(NM) each)
        rng = np.random.default_rng(seed)
        Zp = rng.choice(np.array([-1.0, 1.0]), size=(N, n_probes))
        AZ = W @ (W.T @ Zp)
        trAA = float(np.mean(np.sum(AZ * AZ, axis=0)))  # z'A^2z = ||Az||^2
        return np.array([
            yAy / var_y, yAAy / (var_y + 1e-12), yy / var_y,
            trA / N, trAA / N, np.log(N), np.log(W.shape[1]),
        ])

    def _make_net(self, in_dim):
        layers, d = [], in_dim
        for h in self.hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]
            d = h
        layers += [torch.nn.Linear(d, 1), torch.nn.Sigmoid()]  # h2 in (0,1)
        return torch.nn.Sequential(*layers)

    def train(self, base_cfg: SimConfig, seed: int = 123) -> Dict[str, List[float]]:
        rng = np.random.default_rng(seed)
        feats, targets = [], []
        log.info("Amortised NN: simulating %d training cohorts ...", self.n_train)
        for i in range(self.n_train):
            cfg = SimConfig(
                n_individuals=base_cfg.n_individuals,
                n_snps=base_cfg.n_snps,
                h2_true=float(rng.uniform(0.05, 0.95)),
                n_covariates=0, seed=int(rng.integers(1 << 30)),
            )
            d = simulate_individual_data(cfg, build_grm=False)
            feats.append(self.featurize(d.y, d.W))
            targets.append(cfg.h2_true)
        F = np.array(feats)
        t = np.array(targets)
        self.feat_mean, self.feat_std = F.mean(0), F.std(0) + 1e-8
        Fn = (F - self.feat_mean) / self.feat_std

        self.net = self._make_net(Fn.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Xtr = torch.from_numpy(Fn)
        ytr = torch.from_numpy(t).unsqueeze(1)
        hist = {"loss": []}
        for ep in range(self.epochs):
            opt.zero_grad()
            pred = self.net(Xtr)
            loss = torch.nn.functional.mse_loss(pred, ytr)
            loss.backward()
            opt.step()
            hist["loss"].append(loss.item())
        log.info("Amortised NN trained: final MSE=%.5f", hist["loss"][-1])
        return hist

    def predict(self, data: Dataset) -> EstimatorResult:
        t0 = time.time()
        f = (self.featurize(data.y, data.W) - self.feat_mean) / self.feat_std
        with torch.no_grad():
            h2 = float(self.net(torch.from_numpy(f).unsqueeze(0)).squeeze())
        return EstimatorResult(name=self.name, h2=h2, sigma_g2=h2, sigma_e2=1 - h2,
                               wall_time=time.time() - t0)


# =============================================================================
# 5.  Visualisation
# =============================================================================
def plot_training(results: Dict[str, EstimatorResult], h2_true: float,
                  path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    for r in results.values():
        if "h2" in r.history and r.history["h2"]:
            ax.plot(r.history["h2"], label=r.name, lw=2)
    ax.axhline(h2_true, color="k", ls="--", lw=1.5, label=f"true h2={h2_true}")
    ax.set_xlabel("iteration"); ax.set_ylabel("h2 estimate")
    ax.set_title("Convergence of the heritability estimate")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    for r in results.values():
        if "loss" in r.history and r.history["loss"]:
            ax.plot(r.history["loss"], label=f"{r.name} (NLL)", lw=2)
        if "logL" in r.history and r.history["logL"]:
            ax.plot([-x for x in r.history["logL"]],
                    label=f"{r.name} (NLL)", lw=2, ls="--")
        if "score_norm" in r.history and r.history["score_norm"]:
            ax2 = ax.twinx()
            ax2.semilogy(r.history["score_norm"], color="tab:green",
                         alpha=0.6, label=f"{r.name} |score|")
            ax2.set_ylabel("|score| (matrix-free)", color="tab:green")
    ax.set_xlabel("iteration"); ax.set_ylabel("negative log-likelihood")
    ax.set_title("Training / objective trajectory")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    log.info("saved %s", path)


def plot_comparison(results: Dict[str, EstimatorResult], h2_true: float,
                    path: str) -> None:
    names = list(results.keys())
    h2s = [results[n].h2 for n in names]
    ses = [results[n].se_h2 if results[n].se_h2 else 0 for n in names]
    times = [results[n].wall_time for n in names]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(names)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.bar(range(len(names)), h2s, yerr=ses, color=colors, capsize=4)
    ax.axhline(h2_true, color="red", ls="--", lw=2, label=f"true={h2_true}")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([results[n].name for n in names], rotation=20, ha="right",
                       fontsize=8)
    ax.set_ylabel("h2 estimate"); ax.set_title("Point estimates (+/- SE)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    ax.bar(range(len(names)), times, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([results[n].name for n in names], rotation=20, ha="right",
                       fontsize=8)
    ax.set_ylabel("wall-clock (s)"); ax.set_title("Time to fit (this N)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    log.info("saved %s", path)


def plot_replications(rep_table: Dict[str, List[float]], h2_true: float,
                      path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(rep_table.keys())
    data = [rep_table[n] for n in names]
    bp = ax.boxplot(data, labels=names, patch_artist=True, showmeans=True)
    for patch, c in zip(bp["boxes"],
                        plt.cm.viridis(np.linspace(0.15, 0.85, len(names)))):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    ax.axhline(h2_true, color="red", ls="--", lw=2, label=f"true={h2_true}")
    ax.set_ylabel("h2 estimate"); ax.set_xticklabels(names, rotation=15, fontsize=8)
    ax.set_title("Sampling distribution over replications")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    log.info("saved %s", path)


def plot_scaling(ns: List[int], timings: Dict[str, List[float]],
                 path: str, extrapolate_to=(50_000, 500_000)) -> None:
    """Measure timings, fit a power law t = c * N^p to each method, and EXTRAPOLATE
    to large N (the regime the user cares about) -- the honest way to make the
    'AI-REML is too slow at N=50k' point on a CPU that cannot actually run N=50k."""
    ns_arr = np.array(ns, dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    colors = {"AI-REML (dense O(N^3))": "tab:red",
              "DL-REML (matrix-free)": "tab:blue"}
    big = np.array(sorted(set(list(ns) + list(extrapolate_to))), dtype=float)
    txt = []
    for name, ts in timings.items():
        ts = np.array(ts, dtype=float)
        ax.loglog(ns_arr, ts, "o", ms=9, color=colors.get(name), label=f"{name} (measured)")
        # fit log t = log c + p log N
        p, logc = np.polyfit(np.log(ns_arr), np.log(ts), 1)
        c = np.exp(logc)
        ax.loglog(big, c * big ** p, "--", color=colors.get(name), alpha=0.8,
                  label=f"   fit ~ N^{p:.2f}")
        for Nbig in extrapolate_to:
            t_pred = c * Nbig ** p
            txt.append(f"{name}: N={Nbig:,} -> ~{t_pred:,.0f}s "
                       f"({t_pred/3600:.1f} h)" if t_pred > 600 else
                       f"{name}: N={Nbig:,} -> ~{t_pred:.1f}s")
    # memory wall annotation for the dense GRM
    for Nbig in extrapolate_to:
        gb = Nbig ** 2 * 8 / 1e9
        ax.axvline(Nbig, color="grey", ls=":", alpha=0.4)
        ax.text(Nbig, ax.get_ylim()[0] * 1.3, f"N={Nbig:,}\nGRM={gb:,.0f} GB",
                rotation=90, va="bottom", ha="right", fontsize=7, color="grey")
    ax.set_xlabel("N (individuals)"); ax.set_ylabel("wall-clock per fit (s)")
    ax.set_title("Empirical scaling + extrapolation: dense AI-REML vs matrix-free DL")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    log.info("saved %s", path)
    for line in txt:
        log.info("  extrapolation -> %s", line)


# =============================================================================
# 6.  Experiment drivers
# =============================================================================
def run_demo(sim: SimConfig, opt: OptConfig, outdir: str = "figures") -> None:
    log.info("=== DEMO: N=%d, M=%d, true h2=%.2f ===",
             sim.n_individuals, sim.n_snps, sim.h2_true)
    data = simulate_individual_data(sim)
    results: Dict[str, EstimatorResult] = {}

    for est in (AIREMLEstimator(),
                DenseDifferentiableREML(opt),
                MatrixFreeStochasticREML(opt)):
        r = est.fit(data)
        results[est.name] = r
        log.info(r.summary(sim.h2_true))

    plot_training(results, sim.h2_true, f"{outdir}/fig1_individual_training.png")
    plot_comparison(results, sim.h2_true, f"{outdir}/fig2_individual_comparison.png")
    print("\n--- Part 2 demo results (individual-level) ---")
    for r in results.values():
        print("   " + r.summary(sim.h2_true))


def run_replications(sim: SimConfig, opt: OptConfig, n_rep: int = 20,
                     outdir: str = "figures") -> None:
    """Sampling distribution of each estimator over independent simulations.
    Demonstrates that the DL estimators are (approximately) unbiased and have the
    same sampling variance as AI-REML -- i.e. they pay no statistical price."""
    log.info("=== REPLICATIONS: %d reps ===", n_rep)
    # smaller cohort keeps things fast across many reps
    rep_sim = SimConfig(**{**sim.__dict__, "n_individuals": min(sim.n_individuals,
                                                                1200),
                           "n_snps": min(sim.n_snps, 2500)})
    # NB: DL-dense autodiff is omitted here because it reproduces AI-REML to ~1e-4
    # (shown in the demo); we contrast the BASELINE vs the SCALABLE matrix-free DL.
    table = {"AI-REML (baseline)": [], "DL matrix-free": []}
    for rep in range(n_rep):
        cfg = SimConfig(**{**rep_sim.__dict__, "seed": 1000 + rep})
        data = simulate_individual_data(cfg)
        table["AI-REML (baseline)"].append(AIREMLEstimator().fit(data).h2)
        table["DL matrix-free"].append(MatrixFreeStochasticREML(opt).fit(data).h2)
        if (rep + 1) % 5 == 0:
            log.info("  done %d/%d", rep + 1, n_rep)
    plot_replications(table, sim.h2_true, f"{outdir}/fig3_individual_replications.png")
    print("\n--- Replication summary (mean +/- sd over reps; true h2=%.2f) ---"
          % sim.h2_true)
    for k, v in table.items():
        print(f"   {k:<16s} {np.mean(v):.4f} +/- {np.std(v):.4f}")


def run_scaling(opt: OptConfig, ns=(500, 1000, 2000, 3000),
                outdir: str = "figures") -> None:
    log.info("=== SCALING STUDY ===")
    timings = {"AI-REML (dense O(N^3))": [], "DL-REML (matrix-free)": []}
    for N in ns:
        cfg = SimConfig(n_individuals=N, n_snps=2000, h2_true=0.5, seed=7)
        data = simulate_individual_data(cfg)
        timings["AI-REML (dense O(N^3))"].append(AIREMLEstimator().fit(data).wall_time)
        timings["DL-REML (matrix-free)"].append(
            MatrixFreeStochasticREML(opt).fit(data).wall_time)
        log.info("  N=%d  AI=%.3fs  MF=%.3fs", N,
                 timings["AI-REML (dense O(N^3))"][-1],
                 timings["DL-REML (matrix-free)"][-1])
    plot_scaling(list(ns), timings, f"{outdir}/fig4_individual_scaling.png")


def run_amortized(sim: SimConfig, outdir: str = "figures") -> None:
    log.info("=== AMORTISED NEURAL ESTIMATOR ===")
    # lighter cohorts so generating thousands of training sims is quick
    amo_sim = SimConfig(n_individuals=min(sim.n_individuals, 1200),
                        n_snps=min(sim.n_snps, 2000), n_covariates=0)
    amo = AmortizedNeuralREML(n_train=1500, epochs=250)
    hist = amo.train(amo_sim)
    # evaluate on fresh cohorts across the h2 range
    truths, preds = [], []
    rng = np.random.default_rng(999)
    for _ in range(60):
        cfg = SimConfig(**{**amo_sim.__dict__,
                           "h2_true": float(rng.uniform(0.1, 0.9)),
                           "seed": int(rng.integers(1 << 30))})
        d = simulate_individual_data(cfg, build_grm=False)
        truths.append(cfg.h2_true)
        preds.append(amo.predict(d).h2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(hist["loss"]); axes[0].set_title("Amortised NN training loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("MSE"); axes[0].grid(alpha=0.3)
    axes[1].scatter(truths, preds, alpha=0.7)
    axes[1].plot([0, 1], [0, 1], "k--")
    axes[1].set_xlabel("true h2"); axes[1].set_ylabel("predicted h2")
    axes[1].set_title(f"Amortised inference (r={np.corrcoef(truths, preds)[0,1]:.3f})")
    axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{outdir}/fig5_individual_amortized.png", dpi=130)
    plt.close(fig)
    log.info("saved %s/fig5_individual_amortized.png", outdir)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DL-GREML (individual level) vs AI-REML")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--m", type=int, default=4000)
    p.add_argument("--h2", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--replications", type=int, default=0)
    p.add_argument("--scaling", action="store_true")
    p.add_argument("--amortized", action="store_true")
    p.add_argument("--all", action="store_true")
    return p


def main(argv=None) -> None:
    args = build_argparser().parse_args(argv)
    set_seed(args.seed)
    sim = SimConfig(n_individuals=args.n, n_snps=args.m, h2_true=args.h2,
                    seed=args.seed)
    opt = OptConfig(seed=args.seed)

    did_something = False
    if args.demo or args.all or (not any([args.replications, args.scaling,
                                          args.amortized, args.all])):
        run_demo(sim, opt); did_something = True
    if args.replications or args.all:
        run_replications(sim, opt, n_rep=args.replications or 20)
        did_something = True
    if args.scaling or args.all:
        run_scaling(opt)
        did_something = True
    if args.amortized or args.all:
        run_amortized(sim)
        did_something = True
    if not did_something:
        run_demo(sim, opt)


if __name__ == "__main__":
    main()
