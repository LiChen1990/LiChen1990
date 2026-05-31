#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
demo_plink.py
=============

End-to-end demonstration of running DL-GREML on **real PLINK-format data**:

  (A) Individual-level: simulate genotypes -> write a `.bed/.bim/.fam` fileset ->
      load it back with `plink_io.dataset_from_plink` -> estimate h2 with AI-REML
      and the matrix-free DL solver.

  (B) Summary statistics: simulate a reference panel (`.bed`) + a GWAS summary-stats
      file -> build per-block LD from the panel with `sumstatdata_from_plink` ->
      estimate h2 with the DL summary-statistics solver.

Everything is generated locally (no downloads); swap the synthetic prefixes for
your own PLINK/sumstats paths to run on real data.

Run:  python demo_plink.py
"""
from __future__ import annotations

import logging
import os
import tempfile

import numpy as np

from plink_io import (write_plink, dataset_from_plink, read_sumstats,
                      sumstatdata_from_plink, ld_blocks_from_genotypes)
from dl_greml_individual import AIREMLEstimator, MatrixFreeStochasticREML, OptConfig
from dl_greml_sumstats import DLSumstatsREML

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("demo-plink")


def simulate_genotypes(N, M, seed):
    rng = np.random.default_rng(seed)
    maf = rng.uniform(0.05, 0.5, M)
    return rng.binomial(2, maf, size=(N, M)).astype(float), rng


def demo_individual(h2=0.5, N=1500, M=3000, seed=0):
    log.info("=== (A) Individual-level PLINK demo: N=%d M=%d h2=%.2f ===", N, M, h2)
    G, rng = simulate_genotypes(N, M, seed)
    # standardised genotypes for phenotype simulation (matches GRM convention)
    mean = G.mean(0); sd = G.std(0) + 1e-12
    W = (G - mean) / sd / np.sqrt(M)
    u = rng.normal(size=M)
    g = W @ (u * np.sqrt(h2))
    y = g + rng.normal(0, np.sqrt(1 - h2), size=N)

    prefix = os.path.join(tempfile.mkdtemp(), "cohort")
    write_plink(prefix, G)

    data = dataset_from_plink(prefix, y)          # <-- the wiring
    ai = AIREMLEstimator().fit(data)
    mf = MatrixFreeStochasticREML(OptConfig(seed=0)).fit(data)
    print(f"\n   [individual] true h2={h2}")
    print("   " + ai.summary(h2))
    print("   " + mf.summary(h2))


def demo_sumstats(h2=0.4, n_ref=1000, n_gwas=50000, n_blocks=30, block_size=80,
                  seed=1):
    M = n_blocks * block_size
    log.info("=== (B) Summary-stat PLINK demo: ref N=%d, M=%d, N_gwas=%d, h2=%.2f ===",
             n_ref, M, n_gwas, h2)
    Gref, rng = simulate_genotypes(n_ref, M, seed)
    prefix = os.path.join(tempfile.mkdtemp(), "refpanel")
    snp_ids = [f"rs{j}" for j in range(M)]
    write_plink(prefix, Gref, snp_ids=snp_ids)

    # simulate GWAS Z-scores consistent with the panel LD and known h2
    Rblocks = ld_blocks_from_genotypes(Gref, block_size)
    beta_hat = np.zeros(M)
    for b, R in enumerate(Rblocks):
        p = R.shape[0]; sl = slice(b * block_size, b * block_size + p)
        beta = rng.normal(0, np.sqrt(h2 / M), size=p)
        evals, U = np.linalg.eigh(R); evals = np.clip(evals, 0, None)
        eps = U @ (np.sqrt(evals / n_gwas) * rng.standard_normal(p))
        beta_hat[sl] = R @ beta + eps
    Z = beta_hat * np.sqrt(n_gwas)

    ss_path = prefix + ".sumstats"
    with open(ss_path, "w") as f:
        f.write("SNP\tA1\tA2\tZ\tN\n")
        for j in range(M):
            f.write(f"{snp_ids[j]}\tA\tG\t{Z[j]:.6f}\t{n_gwas}\n")

    data = sumstatdata_from_plink(prefix, read_sumstats(ss_path),
                                  block_size=block_size)        # <-- the wiring
    dl = DLSumstatsREML(jackknife=False).fit(data)
    print(f"\n   [sumstats] true h2={h2}")
    print(f"   DL-REML sumstats (from PLINK panel): h2={dl.h2:.4f} +/- "
          f"{dl.se_h2:.4f}  ({dl.wall_time:.2f}s)")


def main():
    demo_individual()
    demo_sumstats()


if __name__ == "__main__":
    main()
