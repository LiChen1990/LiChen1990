#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plink_io.py
===========

Minimal, dependency-free reader/writer for PLINK 1 binary genotypes
(`.bed`/`.bim`/`.fam`), plus loaders that wire real genotype / reference-panel
data into the two DL-GREML pipelines:

  * `dataset_from_plink(...)`        -> a `Dataset` for dl_greml_individual.py
  * `sumstatdata_from_plink(...)`    -> a `SumstatData` for dl_greml_sumstats.py
                                        (builds per-block LD R from a reference panel)

It also includes `write_plink(...)` so we can synthesise a tiny `.bed` fileset and
test the whole path end-to-end with no downloads.

PLINK1 .bed layout (SNP-major):  3 magic bytes [0x6c, 0x1b, 0x01], then for each
SNP ceil(N/4) bytes, 2 bits per individual.  2-bit code -> dosage convention used
here (count of allele A1):
        0b00 -> 2     0b01 -> missing (NaN)     0b10 -> 1     0b11 -> 0
This is the standard convention (e.g. pandas-plink), and our reader/writer are
mutually consistent so round-trips are exact.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger("plink-io")

_MAGIC = bytes([0x6C, 0x1B, 0x01])
# dosage -> 2-bit code (for writing)
_DOS2CODE = {0: 0b11, 1: 0b10, 2: 0b00}      # missing handled separately as 0b01
# 2-bit code -> dosage (for reading); 0b01 == missing -> NaN
_CODE2DOS = np.array([2.0, np.nan, 1.0, 0.0])


# =============================================================================
# 1.  Low-level .bed / .bim / .fam writer  (for making test data)
# =============================================================================
def write_plink(prefix: str, G: np.ndarray,
                snp_ids: Optional[List[str]] = None,
                sample_ids: Optional[List[str]] = None,
                chrom: Optional[np.ndarray] = None,
                pos: Optional[np.ndarray] = None,
                a1: str = "A", a2: str = "G") -> None:
    """Write an (N x M) dosage matrix (0/1/2, NaN=missing) to PLINK1 binary."""
    N, M = G.shape
    snp_ids = snp_ids or [f"rs{j}" for j in range(M)]
    sample_ids = sample_ids or [f"IND{i}" for i in range(N)]
    chrom = np.ones(M, dtype=int) if chrom is None else np.asarray(chrom)
    pos = np.arange(1, M + 1) if pos is None else np.asarray(pos)

    # ---- .bed (SNP-major) ----
    codes = np.where(np.isnan(G), 0b01,
                     np.select([G == 0, G == 1, G == 2],
                               [0b11, 0b10, 0b00], default=0b01)).astype(np.uint8)
    pad = (-N) % 4
    if pad:
        codes = np.vstack([codes, np.full((pad, M), 0b01, dtype=np.uint8)])
    Np = codes.shape[0]
    # pack 4 individuals/byte, per SNP (column); individual i -> bits [2*(i%4)]
    codes_snpmajor = codes.T.reshape(M, Np // 4, 4)            # (M, bytes, 4)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    packed = np.bitwise_or.reduce(codes_snpmajor << shifts, axis=2).astype(np.uint8)
    with open(prefix + ".bed", "wb") as f:
        f.write(_MAGIC)
        f.write(packed.tobytes())

    # ---- .bim ----
    with open(prefix + ".bim", "w") as f:
        for j in range(M):
            f.write(f"{chrom[j]}\t{snp_ids[j]}\t0\t{pos[j]}\t{a1}\t{a2}\n")
    # ---- .fam ----
    with open(prefix + ".fam", "w") as f:
        for i in range(N):
            f.write(f"{sample_ids[i]}\t{sample_ids[i]}\t0\t0\t0\t-9\n")
    log.info("wrote PLINK fileset %s.{bed,bim,fam}  (N=%d, M=%d)", prefix, N, M)


# =============================================================================
# 2.  Reader
# =============================================================================
@dataclass
class PlinkData:
    G: np.ndarray            # N x M dosages (NaN = missing)
    snp_ids: List[str]
    chrom: np.ndarray
    pos: np.ndarray
    a1: List[str]
    a2: List[str]
    sample_ids: List[str]


def read_bim(prefix: str):
    chrom, snp_ids, pos, a1, a2 = [], [], [], [], []
    with open(prefix + ".bim") as f:
        for line in f:
            c, rsid, _cm, bp, al1, al2 = line.split()
            chrom.append(int(c)); snp_ids.append(rsid); pos.append(int(bp))
            a1.append(al1); a2.append(al2)
    return np.array(chrom), snp_ids, np.array(pos), a1, a2


def read_fam(prefix: str) -> List[str]:
    ids = []
    with open(prefix + ".fam") as f:
        for line in f:
            ids.append(line.split()[1])
    return ids


def read_bed(prefix: str) -> PlinkData:
    """Read a PLINK1 binary fileset into an (N x M) dosage matrix."""
    chrom, snp_ids, pos, a1, a2 = read_bim(prefix)
    sample_ids = read_fam(prefix)
    N, M = len(sample_ids), len(snp_ids)
    bytes_per_snp = (N + 3) // 4
    raw = np.fromfile(prefix + ".bed", dtype=np.uint8)
    if raw[:3].tobytes() != _MAGIC:
        raise ValueError("not a SNP-major PLINK1 .bed file (bad magic bytes)")
    raw = raw[3:].reshape(M, bytes_per_snp)
    # unpack 2-bit codes -> (M, bytes*4)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    codes = (raw[:, :, None] >> shifts) & 0b11                 # (M, bytes, 4)
    codes = codes.reshape(M, bytes_per_snp * 4)[:, :N]         # drop padding
    G = _CODE2DOS[codes].T                                     # (N, M)
    return PlinkData(G=G, snp_ids=snp_ids, chrom=chrom, pos=pos,
                     a1=a1, a2=a2, sample_ids=sample_ids)


# =============================================================================
# 3.  Genotype helpers
# =============================================================================
def mean_impute(G: np.ndarray) -> np.ndarray:
    """Replace missing dosages with the per-SNP mean (standard for GRM/LD)."""
    G = G.copy()
    col_mean = np.nanmean(G, axis=0)
    idx = np.where(np.isnan(G))
    G[idx] = np.take(col_mean, idx[1])
    return G


def standardize_genotypes(G: np.ndarray, scale_by_M: bool = True) -> np.ndarray:
    """Column-standardise and (optionally) divide by sqrt(M) so that A = W W^T has
    unit-ish diagonal -- matches the convention in dl_greml_individual.py."""
    G = mean_impute(G)
    mean = G.mean(0)
    sd = G.std(0) + 1e-12
    W = (G - mean) / sd
    if scale_by_M:
        W /= np.sqrt(G.shape[1])
    return W


def ld_blocks_from_genotypes(G: np.ndarray, block_size: int) -> List[np.ndarray]:
    """Build per-block LD correlation matrices R from a reference panel."""
    G = mean_impute(G)
    M = G.shape[1]
    blocks = []
    for start in range(0, M, block_size):
        Gb = G[:, start:start + block_size]
        Gc = Gb - Gb.mean(0)
        sd = Gc.std(0) + 1e-12
        Gn = Gc / sd
        R = (Gn.T @ Gn) / Gb.shape[0]
        blocks.append(0.5 * (R + R.T))
    return blocks


# =============================================================================
# 4.  Loaders into the two DL-GREML pipelines
# =============================================================================
def dataset_from_plink(bed_prefix: str, y: np.ndarray,
                       covariates: Optional[np.ndarray] = None,
                       build_grm: bool = True):
    """Build a `Dataset` (for dl_greml_individual.py) from a PLINK fileset + a
    phenotype vector `y` (+ optional covariate matrix, intercept added here)."""
    from dl_greml_individual import Dataset
    pk = read_bed(bed_prefix)
    W = standardize_genotypes(pk.G, scale_by_M=True)
    N = W.shape[0]
    X = np.ones((N, 1)) if covariates is None else \
        np.column_stack([np.ones(N), covariates])
    A = (W @ W.T) if build_grm else None
    return Dataset(W=W, A=A, X=X, y=np.asarray(y, float), h2_true=np.nan,
                   sigma_g2=np.nan, sigma_e2=np.nan)


def read_sumstats(path: str) -> dict:
    """Read a whitespace-delimited GWAS summary-statistics file with a header
    containing at least columns SNP, Z, N (A1/A2 optional)."""
    with open(path) as f:
        header = f.readline().split()
    col = {name: i for i, name in enumerate(header)}
    for req in ("SNP", "Z", "N"):
        if req not in col:
            raise ValueError(f"sumstats file missing required column '{req}'")
    snp, z, n = [], [], []
    with open(path) as f:
        next(f)
        for line in f:
            p = line.split()
            snp.append(p[col["SNP"]]); z.append(float(p[col["Z"]]))
            n.append(float(p[col["N"]]))
    return {"SNP": snp, "Z": np.array(z), "N": np.array(n)}


def sumstatdata_from_plink(bed_prefix: str, sumstats: dict, block_size: int,
                           eig_rel_cutoff: float = 1e-3):
    """Build a `SumstatData` (for dl_greml_sumstats.py) from a reference-panel
    PLINK fileset + GWAS summary statistics.

    Z-scores are converted to (approx) marginal effect estimates beta_hat = Z/sqrt(N)
    so the HDL/HEELS-family likelihood  beta_hat ~ N(0, (h2/M)R^2 + sigma_e2 R)
    applies directly.  LD blocks R come from the reference panel.
    """
    from dl_greml_sumstats import LDBlock, SumstatData
    pk = read_bed(bed_prefix)
    zmap = {s: (zz, nn) for s, zz, nn in
            zip(sumstats["SNP"], sumstats["Z"], sumstats["N"])}
    # keep SNPs present in both, in reference-panel order
    keep = [j for j, s in enumerate(pk.snp_ids) if s in zmap]
    if not keep:
        raise ValueError("no overlapping SNPs between PLINK panel and sumstats")
    G = mean_impute(pk.G[:, keep])
    snp_kept = [pk.snp_ids[j] for j in keep]
    Z = np.array([zmap[s][0] for s in snp_kept])
    Nbar = float(np.mean([zmap[s][1] for s in snp_kept]))
    beta_hat = Z / np.sqrt(Nbar)
    M = len(keep)

    blocks = []
    for start in range(0, M, block_size):
        sl = slice(start, start + block_size)
        Gb = G[:, sl]
        Gc = Gb - Gb.mean(0); sd = Gc.std(0) + 1e-12
        R = ((Gc / sd).T @ (Gc / sd)) / Gb.shape[0]
        R = 0.5 * (R + R.T)
        evals, U = np.linalg.eigh(R)
        evals = np.clip(evals, 0.0, None)
        keep_e = evals > eig_rel_cutoff * evals.max()
        blocks.append(LDBlock(eigvals=evals[keep_e],
                              rotated_stats=(U.T @ beta_hat[sl])[keep_e],
                              annotation=0, n_snps=Gb.shape[1]))
    return SumstatData(blocks=blocks, h2_true=np.nan, n_gwas=Nbar, M=M,
                       annot_snp_counts=np.array([M]),
                       true_h2_per_annot=np.array([np.nan]),
                       sigma_e2_true=1.0 / Nbar)
