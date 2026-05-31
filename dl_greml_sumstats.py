#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dl_greml_sumstats.py
====================

Adapting "DL-GREML" to GWAS SUMMARY STATISTICS, benchmarked against a faithful
re-implementation of the HEELS / HDL summary-statistics likelihood.

--------------------------------------------------------------------------------
WHY DOES DL-GREML TRANSFER TO SUMMARY STATISTICS AT ALL?
--------------------------------------------------------------------------------
GREML on individual data maximises a Gaussian likelihood whose covariance is a
sum of variance components:  Cov(y) = A*sigma_g^2 + I*sigma_e^2.

The summary-statistics methods (HDL, HEELS, sHDL, graphREML) maximise a Gaussian
likelihood TOO -- just with a different covariance, built from the LD matrix R
instead of the GRM A.  Under the (infinitesimal) model, true standardised effects
are  beta ~ N(0, (h2/M) I)  and the GWAS marginal estimates within an LD block are

        beta_hat = R beta + eps ,     eps ~ N(0, sigma_e^2 R),     so
        beta_hat ~ N( 0,  (h2/M) R^2  +  sigma_e^2 R ) .                (*)

That is structurally identical to individual-level GREML: TWO variance components
((h2/M) and sigma_e^2) multiplying TWO known matrices (R^2 and R).  Maximising (*)
over (h2, sigma_e^2) is exactly what HDL/HEELS do.  So the SAME differentiable
optimisation we used for individual data applies verbatim -- we only swap the
"kernel".

KEY COMPUTATIONAL TRICK (shared with HDL): eigendecompose each LD block
R = U diag(lambda) U^T.  Rotating the statistics  r = U^T beta_hat  makes the
covariance DIAGONAL:
        r_i ~ N( 0,  v_i ),   v_i = (h2/M) lambda_i^2 + sigma_e^2 lambda_i .
The log-likelihood is then a sum of independent 1-D Gaussians -- trivial to
evaluate, differentiate, and put on a GPU.

--------------------------------------------------------------------------------
WHAT THE THREE RELATED METHODS DO (and how this file mirrors them)
--------------------------------------------------------------------------------
  * HEELS   (Li, Mazumder & Lin 2023): local h2 from Z-scores + empirical LD,
            solving REML-score equations; LD stored as low-rank + banded.
  * HDL/sHDL(Ning, Pawitan & Shen 2020/2024): full-likelihood on eigen-decomposed
            LD blocks; sHDL adds functional-annotation STRATIFICATION for
            heritability enrichment.
  * graphREML (Li ... O'Connor 2024): likelihood-based PARTITIONING using sparse
            LD graphical-model (LDGM) precision matrices + block jackknife SEs.

This file implements:
  1. SummaryStatLikelihood  -- the exact eigen-likelihood (*), numpy + torch.
  2. HEELSLikeBaseline      -- classical optimiser (L-BFGS-B / Newton) on (*),
                               i.e. a faithful HEELS/HDL-family REFERENCE estimator.
  3. DLSumstatsREML         -- autodiff (PyTorch + Adam) on the SAME likelihood,
                               with a STRATIFIED (sHDL/graphREML-style) partitioning
                               mode and block-jackknife standard errors.

Run:
    python dl_greml_sumstats.py --demo           # total-h2: DL vs HEELS-like
    python dl_greml_sumstats.py --stratified     # annotation enrichment (sHDL-style)
    python dl_greml_sumstats.py --all

NOTE: HEELSLikeBaseline is a faithful re-implementation of the summary-statistics
likelihood these methods optimise -- NOT the published HEELS software.  It exists
so the comparison runs end-to-end on synthetic data with no external downloads.
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
torch.set_default_dtype(torch.float64)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("dl-greml-ss")


# =============================================================================
# 1.  Configuration & data containers
# =============================================================================
@dataclass
class SumstatConfig:
    n_blocks: int = 40
    block_size: int = 100          # SNPs per LD block  -> M = n_blocks*block_size
    h2_true: float = 0.4
    n_gwas: int = 50_000           # GWAS sample size (the N that makes AI-REML cry)
    n_ref: int = 1000              # reference-panel haplotypes used to estimate LD
    ld_decay: float = 0.85         # AR(1) decay of the latent LD process
    eig_rel_cutoff: float = 1e-3   # drop LD eigenvalues below cutoff*lambda_max
    n_annotations: int = 1         # >1 => stratified (sHDL/graphREML-style)
    enrichment: float = 3.0        # per-SNP h2 multiplier for annotation 0 vs rest
    seed: int = 0


@dataclass
class LDBlock:
    """Eigendecomposition of one LD block plus its rotated GWAS statistics."""
    eigvals: np.ndarray            # lambda_i (kept, above cutoff)
    rotated_stats: np.ndarray      # r_i = (U^T beta_hat)_i
    annotation: int                # which annotation category this block belongs to
    n_snps: int


@dataclass
class SumstatData:
    blocks: List[LDBlock]
    h2_true: float
    n_gwas: int
    M: int                                  # total SNPs
    annot_snp_counts: np.ndarray            # M_c per annotation
    true_h2_per_annot: np.ndarray           # ground-truth partitioned h2
    sigma_e2_true: float


@dataclass
class SumstatResult:
    name: str
    h2: float
    h2_per_annot: np.ndarray
    enrichment: np.ndarray
    sigma_e2: float
    se_h2: Optional[float] = None
    se_enrichment: Optional[np.ndarray] = None
    n_iter: int = 0
    wall_time: float = 0.0
    history: Dict[str, List[float]] = field(default_factory=dict)

    def summary(self, truth: Optional[float] = None) -> str:
        err = "" if truth is None else f" (err={self.h2 - truth:+.4f})"
        se = "" if self.se_h2 is None else f" +/- {self.se_h2:.4f}"
        return (f"{self.name:<32s} h2={self.h2:.4f}{se}{err} "
                f"| sigma_e2={self.sigma_e2:.2e} | iters={self.n_iter} "
                f"| {self.wall_time:.3f}s")


# =============================================================================
# 2.  Simulator: reference-panel LD + GWAS summary statistics
# =============================================================================
def _simulate_ld_block(p: int, n_ref: int, decay: float,
                       rng: np.random.Generator) -> np.ndarray:
    """
    Build a realistic empirical LD matrix R for one block from a simulated
    reference panel.  Haplotypes come from a latent AR(1) Gaussian thresholded to
    {0,1} alleles; genotype = sum of two haplotypes; R = corr(genotypes).  This
    reproduces realistic LD decay AND a finite-sample eigenvalue spectrum (which is
    why eigenvalue thresholding matters -- exactly as in HDL/HEELS).
    """
    idx = np.arange(p)
    cov = decay ** np.abs(idx[:, None] - idx[None, :])   # AR(1) latent correlation
    L = np.linalg.cholesky(cov + 1e-8 * np.eye(p))
    maf = rng.uniform(0.05, 0.5, size=p)
    thr = -np.array([_norm_ppf(m) for m in maf])         # threshold for allele=1
    G = np.zeros((n_ref, p))
    for _ in range(2):                                   # two haplotype layers
        z = rng.standard_normal((n_ref, p)) @ L.T
        G += (z > thr).astype(np.float64)
    # correlation matrix (population LD estimated from the reference panel)
    Gc = G - G.mean(0)
    sd = Gc.std(0) + 1e-12
    Gn = Gc / sd
    R = (Gn.T @ Gn) / n_ref
    R = 0.5 * (R + R.T)
    return R


def _norm_ppf(p: float) -> float:
    """Inverse normal CDF (Acklam approximation) -- avoids a scipy.stats import."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = np.sqrt(-2 * np.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = np.sqrt(-2 * np.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def simulate_sumstats(cfg: SumstatConfig) -> SumstatData:
    """Simulate per-block LD + GWAS marginal effect estimates under model (*)."""
    rng = np.random.default_rng(cfg.seed)
    M = cfg.n_blocks * cfg.block_size

    # assign blocks to annotation categories (round-robin) & set per-SNP variance.
    # annotation 0 is "enriched" (per-SNP h2 multiplied by cfg.enrichment).
    block_annot = np.array([b % cfg.n_annotations for b in range(cfg.n_blocks)])
    weights = np.ones(cfg.n_annotations)
    weights[0] = cfg.enrichment
    annot_snp_counts = np.array(
        [np.sum(block_annot == c) * cfg.block_size for c in range(cfg.n_annotations)])
    # normalise so total genetic variance == h2_true
    per_snp_base = cfg.h2_true / np.sum(annot_snp_counts * weights[np.arange(
        cfg.n_annotations)] / 1.0)  # solve sum_c M_c * (base*w_c) = h2
    per_snp_var = per_snp_base * weights            # per-SNP variance by annotation
    true_h2_per_annot = annot_snp_counts * per_snp_var

    sigma_e2 = 1.0 / cfg.n_gwas                      # marginal sampling variance scale
    blocks: List[LDBlock] = []
    for b in range(cfg.n_blocks):
        p = cfg.block_size
        c = int(block_annot[b])
        R = _simulate_ld_block(p, cfg.n_ref, cfg.ld_decay, rng)
        evals, U = np.linalg.eigh(R)
        evals = np.clip(evals, 0.0, None)
        # true effects and GWAS marginal estimates:  beta_hat = R beta + eps
        beta = rng.normal(0.0, np.sqrt(per_snp_var[c]), size=p)
        # eps ~ N(0, sigma_e2 * R) drawn via the eigenbasis
        z = rng.standard_normal(p)
        eps = U @ (np.sqrt(np.maximum(evals, 0.0) * sigma_e2) * z)
        beta_hat = R @ beta + eps
        # rotate & threshold tiny eigenvalues (HDL/HEELS-style regularisation)
        keep = evals > cfg.eig_rel_cutoff * evals.max()
        blocks.append(LDBlock(
            eigvals=evals[keep],
            rotated_stats=(U.T @ beta_hat)[keep],
            annotation=c, n_snps=p))
    return SumstatData(blocks=blocks, h2_true=cfg.h2_true, n_gwas=cfg.n_gwas, M=M,
                       annot_snp_counts=annot_snp_counts,
                       true_h2_per_annot=true_h2_per_annot, sigma_e2_true=sigma_e2)


# =============================================================================
# 3.  The shared likelihood (model *)
# =============================================================================
class SummaryStatLikelihood:
    """
    Negative log-likelihood of model (*), summed over blocks, in the eigenbasis.
    Per eigenvalue i in a block of annotation c:
        v_i = tau_c * lambda_i^2  +  sigma_e2 * lambda_i ,   r_i ~ N(0, v_i)
    where tau_c = (per-SNP heritability of annotation c).  Total/partitioned h2:
        h2_c = tau_c * M_c ,   h2 = sum_c h2_c .

    Provides a numpy path (with analytic gradient, for the classical baseline) and
    a torch path (for autodiff).  `params = [tau_0..tau_{C-1}, sigma_e2]`.
    """

    def __init__(self, data: SumstatData):
        self.data = data
        self.C = int(data.annot_snp_counts.shape[0])
        # flatten blocks for speed: arrays of (lambda, r, annot)
        self.lam = np.concatenate([b.eigvals for b in data.blocks])
        self.r = np.concatenate([b.rotated_stats for b in data.blocks])
        self.annot = np.concatenate(
            [np.full(b.eigvals.shape[0], b.annotation) for b in data.blocks])
        self.lam2 = self.lam ** 2

    # ---- numpy NLL + analytic gradient (classical optimiser) ----
    def nll_grad(self, params: np.ndarray) -> Tuple[float, np.ndarray]:
        tau = params[:self.C]
        se2 = params[self.C]
        tau_i = tau[self.annot]
        v = tau_i * self.lam2 + se2 * self.lam
        v = np.maximum(v, 1e-300)
        nll = 0.5 * np.sum(np.log(2 * np.pi * v) + self.r ** 2 / v)
        # dNLL/dv_i = 0.5 (1/v - r^2/v^2)
        dv = 0.5 * (1.0 / v - self.r ** 2 / v ** 2)
        grad = np.zeros(self.C + 1)
        for c in range(self.C):
            mask = self.annot == c
            grad[c] = np.sum(dv[mask] * self.lam2[mask])
        grad[self.C] = np.sum(dv * self.lam)
        return nll, grad

    # ---- torch NLL (autodiff) ----
    def nll_torch(self, params_t: torch.Tensor) -> torch.Tensor:
        tau = params_t[:self.C]
        se2 = params_t[self.C]
        lam = torch.from_numpy(self.lam)
        lam2 = torch.from_numpy(self.lam2)
        r = torch.from_numpy(self.r)
        annot = torch.from_numpy(self.annot.astype(np.int64))
        tau_i = tau[annot]
        v = tau_i * lam2 + se2 * lam
        v = torch.clamp(v, min=1e-300)
        return 0.5 * torch.sum(torch.log(2 * np.pi * v) + r ** 2 / v)

    def h2_from_params(self, params: np.ndarray) -> Tuple[float, np.ndarray]:
        tau = np.asarray(params[:self.C])
        h2_c = tau * self.data.annot_snp_counts
        return float(h2_c.sum()), h2_c

    def enrichment(self, h2_c: np.ndarray) -> np.ndarray:
        M = self.data.M
        frac_h2 = h2_c / max(h2_c.sum(), 1e-30)
        frac_snp = self.data.annot_snp_counts / M
        return frac_h2 / np.maximum(frac_snp, 1e-30)


# =============================================================================
# 4a.  Classical HEELS/HDL-family baseline
# =============================================================================
class HEELSLikeBaseline:
    """
    Reference estimator: maximise the summary-statistics likelihood (*) with a
    classical optimiser (L-BFGS-B with analytic gradient + positivity bounds), and
    obtain SEs from the inverse numerical Hessian.  Faithful to the HEELS/HDL
    estimating-equation target; not the published software.
    """
    name = "HEELS/HDL-like (baseline)"

    def fit(self, data: SumstatData) -> SumstatResult:
        t0 = time.time()
        lik = SummaryStatLikelihood(data)
        C = lik.C
        # init: per-SNP var ~ 0.3/M, sigma_e2 ~ 1/N
        x0 = np.concatenate([np.full(C, 0.3 / data.M), [1.0 / data.n_gwas]])
        bounds = [(1e-12, None)] * C + [(1e-12, None)]
        res = optimize.minimize(
            lambda x: lik.nll_grad(x), x0, jac=True, method="L-BFGS-B",
            bounds=bounds, options={"maxiter": 500, "ftol": 1e-12})
        h2, h2_c = lik.h2_from_params(res.x)
        enr = lik.enrichment(h2_c)
        se_h2 = self._se_total_h2(lik, res.x)
        return SumstatResult(
            name=self.name, h2=h2, h2_per_annot=h2_c, enrichment=enr,
            sigma_e2=float(res.x[C]), se_h2=se_h2, n_iter=int(res.nit),
            wall_time=time.time() - t0)

    @staticmethod
    def _se_total_h2(lik: SummaryStatLikelihood, x: np.ndarray) -> Optional[float]:
        # numerical Hessian of NLL -> Var(params) = H^{-1};  h2 = sum_c tau_c M_c
        eps = 1e-6 * (np.abs(x) + 1e-8)
        n = x.size
        H = np.zeros((n, n))
        g0 = lik.nll_grad(x)[1]
        for j in range(n):
            xp = x.copy(); xp[j] += eps[j]
            gp = lik.nll_grad(xp)[1]
            H[:, j] = (gp - g0) / eps[j]
        H = 0.5 * (H + H.T)
        try:
            cov = np.linalg.inv(H)
            g = np.concatenate([lik.data.annot_snp_counts, [0.0]])  # d h2 / d params
            return float(np.sqrt(max(g @ cov @ g, 0.0)))
        except np.linalg.LinAlgError:
            return None


# =============================================================================
# 4b.  DL (autodiff) summary-statistics REML  -- with stratification
# =============================================================================
class DLSumstatsREML:
    """
    The "DL-GREML for summary statistics": minimise the SAME negative
    log-likelihood (*) with autodiff + Adam, over an unconstrained reparametrisation
    tau_c = softplus(a_c), sigma_e2 = softplus(s).  Supports stratified partitioning
    (one tau per annotation -> sHDL/graphREML-style enrichment) and computes block
    JACKKNIFE standard errors, the field-standard for enrichment inference.
    """
    name = "DL-REML sumstats (autodiff)"

    def __init__(self, max_iter: int = 1500, lr: float = 0.05, tol: float = 1e-9,
                 jackknife: bool = True, verbose: bool = False):
        self.max_iter = max_iter
        self.lr = lr
        self.tol = tol
        self.jackknife = jackknife
        self.verbose = verbose

    def _optimise(self, lik: SummaryStatLikelihood, track: bool = False,
                  init: Optional[np.ndarray] = None
                  ) -> Tuple[np.ndarray, Dict[str, List[float]]]:
        C = lik.C
        # init params (unconstrained); softplus^{-1}.  A warm-start `init` (e.g. the
        # full-data solution) makes jackknife refits converge in a few iterations.
        if init is None:
            init = np.concatenate([np.full(C, 0.3 / lik.data.M),
                                   [1.0 / lik.data.n_gwas]])
        a = torch.tensor(np.log(np.expm1(np.clip(init, 1e-12, None))),
                         requires_grad=True)
        opt = torch.optim.Adam([a], lr=self.lr)
        hist = {"h2": [], "loss": []}
        prev = None
        for it in range(self.max_iter):
            opt.zero_grad()
            params = torch.nn.functional.softplus(a)
            loss = lik.nll_torch(params)
            loss.backward()
            opt.step()
            if track:
                with torch.no_grad():
                    p = torch.nn.functional.softplus(a).numpy()
                    h2, _ = lik.h2_from_params(p)
                    hist["h2"].append(h2)
                    hist["loss"].append(loss.item())
            if prev is not None and abs(prev - loss.item()) < self.tol:
                break
            prev = loss.item()
        # L-BFGS polish
        lbfgs = torch.optim.LBFGS([a], lr=0.5, max_iter=60,
                                  line_search_fn="strong_wolfe")

        def closure():
            lbfgs.zero_grad()
            loss = lik.nll_torch(torch.nn.functional.softplus(a))
            loss.backward()
            return loss
        lbfgs.step(closure)
        with torch.no_grad():
            params = torch.nn.functional.softplus(a).numpy()
        return params, hist

    def fit(self, data: SumstatData) -> SumstatResult:
        t0 = time.time()
        lik = SummaryStatLikelihood(data)
        params, hist = self._optimise(lik, track=True)
        h2, h2_c = lik.h2_from_params(params)
        enr = lik.enrichment(h2_c)

        # SE strategy: cheap autodiff Hessian for a quick total-h2 SE; block
        # jackknife (field standard) when partitioning / enrichment SEs are wanted.
        if self.jackknife:
            se_h2, se_enr = self._block_jackknife(data, warm=params)
        else:
            se_h2, se_enr = self._se_hessian(lik, params), None

        return SumstatResult(
            name=self.name, h2=h2, h2_per_annot=h2_c, enrichment=enr,
            sigma_e2=float(params[lik.C]), se_h2=se_h2, se_enrichment=se_enr,
            n_iter=len(hist["loss"]), wall_time=time.time() - t0, history=hist)

    def _se_hessian(self, lik: SummaryStatLikelihood,
                    params: np.ndarray) -> Optional[float]:
        """Total-h2 SE from the autodiff Hessian of the NLL (delta method)."""
        th = torch.tensor(params, requires_grad=True)
        try:
            H = torch.autograd.functional.hessian(lik.nll_torch, th)
            cov = torch.linalg.inv(H).numpy()
            g = np.concatenate([lik.data.annot_snp_counts, [0.0]])  # d h2 / d params
            return float(np.sqrt(max(g @ cov @ g, 0.0)))
        except Exception:
            return None

    def _block_jackknife(self, data: SumstatData, warm: Optional[np.ndarray] = None
                         ) -> Tuple[float, np.ndarray]:
        """Leave-one-block-out jackknife -> SEs for total h2 and enrichment
        (the standard error model used by S-LDSC / graphREML).  Each refit is
        warm-started from the full-data solution, so it converges in a few steps."""
        B = len(data.blocks)
        h2_ps, enr_ps = [], []
        # turn off jackknife + tracking inside the loop for speed
        inner = DLSumstatsREML(max_iter=250, lr=self.lr, jackknife=False)
        for b in range(B):
            sub = SumstatData(
                blocks=[blk for j, blk in enumerate(data.blocks) if j != b],
                h2_true=data.h2_true, n_gwas=data.n_gwas, M=data.M,
                annot_snp_counts=data.annot_snp_counts,
                true_h2_per_annot=data.true_h2_per_annot,
                sigma_e2_true=data.sigma_e2_true)
            lik = SummaryStatLikelihood(sub)
            p, _ = inner._optimise(lik, track=False, init=warm)
            h2, h2_c = lik.h2_from_params(p)
            h2_ps.append(h2)
            enr_ps.append(lik.enrichment(h2_c))
        h2_ps = np.array(h2_ps)
        enr_ps = np.array(enr_ps)
        # delete-1 jackknife variance
        se_h2 = float(np.sqrt((B - 1) / B * np.sum((h2_ps - h2_ps.mean()) ** 2)))
        se_enr = np.sqrt((B - 1) / B *
                         np.sum((enr_ps - enr_ps.mean(0)) ** 2, axis=0))
        return se_h2, se_enr


# =============================================================================
# 5.  Visualisation
# =============================================================================
def plot_total_h2(results: Dict[str, SumstatResult], data: SumstatData,
                  path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    # (a) training curve
    ax = axes[0]
    for r in results.values():
        if r.history.get("h2"):
            ax.plot(r.history["h2"], lw=2, label=r.name)
    ax.axhline(data.h2_true, color="k", ls="--", label=f"true={data.h2_true}")
    ax.set_xlabel("iteration"); ax.set_ylabel("h2"); ax.legend(fontsize=8)
    ax.set_title("DL training trajectory"); ax.grid(alpha=0.3)
    # (b) point estimates
    ax = axes[1]
    names = list(results.keys())
    h2s = [results[n].h2 for n in names]
    ses = [results[n].se_h2 or 0 for n in names]
    ax.bar(range(len(names)), h2s, yerr=ses, capsize=5,
           color=plt.cm.plasma(np.linspace(0.2, 0.7, len(names))))
    ax.axhline(data.h2_true, color="red", ls="--", lw=2, label=f"true={data.h2_true}")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([results[n].name for n in names], rotation=15, ha="right",
                       fontsize=8)
    ax.set_ylabel("h2 estimate"); ax.set_title("Estimates (+/- SE)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    # (c) timing
    ax = axes[2]
    times = [results[n].wall_time for n in names]
    ax.bar(range(len(names)), times,
           color=plt.cm.plasma(np.linspace(0.2, 0.7, len(names))))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([results[n].name for n in names], rotation=15, ha="right",
                       fontsize=8)
    ax.set_ylabel("wall-clock (s)"); ax.set_title("Time to fit")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    log.info("saved %s", path)


def plot_stratified(result: SumstatResult, data: SumstatData, path: str) -> None:
    C = data.annot_snp_counts.shape[0]
    x = np.arange(C)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    # partitioned h2
    ax = axes[0]
    ax.bar(x - 0.2, data.true_h2_per_annot, 0.4, label="true", color="lightgray",
           edgecolor="k")
    ax.bar(x + 0.2, result.h2_per_annot, 0.4, label="DL estimate", color="tab:purple")
    ax.set_xticks(x); ax.set_xlabel("annotation")
    ax.set_ylabel("partitioned h2"); ax.set_title("Heritability partitioning")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    # enrichment with jackknife SE
    ax = axes[1]
    true_enr = (data.true_h2_per_annot / data.true_h2_per_annot.sum()) / \
               (data.annot_snp_counts / data.M)
    yerr = result.se_enrichment if result.se_enrichment is not None else None
    ax.bar(x - 0.2, true_enr, 0.4, label="true", color="lightgray", edgecolor="k")
    ax.bar(x + 0.2, result.enrichment, 0.4, yerr=yerr, capsize=5,
           label="DL estimate", color="tab:green")
    ax.axhline(1.0, color="k", ls=":", alpha=0.6)
    ax.set_xticks(x); ax.set_xlabel("annotation")
    ax.set_ylabel("enrichment"); ax.set_title("Enrichment (sHDL/graphREML-style)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    log.info("saved %s", path)


# =============================================================================
# 6.  Drivers
# =============================================================================
def run_demo(cfg: SumstatConfig, outdir: str = "figures") -> None:
    cfg = SumstatConfig(**{**cfg.__dict__, "n_annotations": 1})
    log.info("=== SUMSTATS DEMO: %d blocks x %d SNPs (M=%d), N_gwas=%d, h2=%.2f ===",
             cfg.n_blocks, cfg.block_size, cfg.n_blocks * cfg.block_size,
             cfg.n_gwas, cfg.h2_true)
    data = simulate_sumstats(cfg)
    results = {}
    # total-h2 comparison: both use a fast Hessian-based SE (apples-to-apples timing)
    for est in (HEELSLikeBaseline(), DLSumstatsREML(jackknife=False)):
        r = est.fit(data)
        results[est.name] = r
        log.info(r.summary(cfg.h2_true))
    plot_total_h2(results, data, f"{outdir}/fig6_sumstats_total_h2.png")
    print("\n--- Part 4 demo (summary statistics, total h2) ---")
    for r in results.values():
        print("   " + r.summary(cfg.h2_true))


def run_stratified(cfg: SumstatConfig, outdir: str = "figures") -> None:
    cfg = SumstatConfig(**{**cfg.__dict__, "n_annotations": 4, "enrichment": 4.0})
    log.info("=== STRATIFIED (sHDL/graphREML-style) : %d annotations ===",
             cfg.n_annotations)
    data = simulate_sumstats(cfg)
    dl = DLSumstatsREML(jackknife=True)
    r = dl.fit(data)
    log.info(r.summary(cfg.h2_true))
    log.info("  true enrichment      = %s",
             np.array2string((data.true_h2_per_annot / data.true_h2_per_annot.sum())
                             / (data.annot_snp_counts / data.M), precision=2))
    log.info("  estimated enrichment = %s +/- %s",
             np.array2string(r.enrichment, precision=2),
             np.array2string(r.se_enrichment, precision=2)
             if r.se_enrichment is not None else "NA")
    plot_stratified(r, data, f"{outdir}/fig7_sumstats_stratified.png")
    print("\n--- Part 4 stratified (heritability enrichment) ---")
    print(f"   total h2: est={r.h2:.4f} +/- {r.se_h2:.4f} (true {cfg.h2_true})")
    for c in range(cfg.n_annotations):
        print(f"   annot {c}: h2={r.h2_per_annot[c]:.4f} "
              f"enrichment={r.enrichment[c]:.2f} +/- "
              f"{r.se_enrichment[c]:.2f}" if r.se_enrichment is not None else "")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DL-GREML on GWAS summary statistics")
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--block-size", type=int, default=100)
    p.add_argument("--h2", type=float, default=0.4)
    p.add_argument("--n-gwas", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--stratified", action="store_true")
    p.add_argument("--all", action="store_true")
    return p


def main(argv=None) -> None:
    args = build_argparser().parse_args(argv)
    cfg = SumstatConfig(n_blocks=args.blocks, block_size=args.block_size,
                        h2_true=args.h2, n_gwas=args.n_gwas, seed=args.seed)
    if args.demo or args.all or not (args.stratified or args.all):
        run_demo(cfg)
    if args.stratified or args.all:
        run_stratified(cfg)


if __name__ == "__main__":
    main()
