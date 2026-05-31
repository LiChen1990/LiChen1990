#!/usr/bin/env python3
"""
Fast smoke tests for both DL-GREML implementations.  No pytest required:

    python tests/test_smoke.py

Checks (on tiny problems, a few seconds total):
  * AI-REML and DL-dense REML agree to ~1e-2 on individual data.
  * Matrix-free DL-REML recovers a sensible h2.
  * DL summary-statistics REML agrees with the HEELS/HDL-like baseline.
  * Stratified enrichment ranks the enriched annotation highest.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dl_greml_individual import (SimConfig, OptConfig, simulate_individual_data,
                                 AIREMLEstimator, DenseDifferentiableREML,
                                 MatrixFreeStochasticREML)
from dl_greml_sumstats import (SumstatConfig, simulate_sumstats,
                               HEELSLikeBaseline, DLSumstatsREML)


def test_individual_methods_agree():
    cfg = SimConfig(n_individuals=600, n_snps=1500, h2_true=0.5, seed=1)
    data = simulate_individual_data(cfg)
    opt = OptConfig(seed=0, max_iter=300)
    ai = AIREMLEstimator().fit(data)
    dl = DenseDifferentiableREML(opt, compute_se=False).fit(data)
    mf = MatrixFreeStochasticREML(opt).fit(data)
    assert 0.0 < ai.h2 < 1.0
    assert abs(ai.h2 - dl.h2) < 1e-2, f"AI={ai.h2} vs DL-dense={dl.h2}"
    assert abs(ai.h2 - mf.h2) < 0.08, f"AI={ai.h2} vs matrix-free={mf.h2}"
    print(f"[OK] individual: AI={ai.h2:.4f} dense={dl.h2:.4f} mf={mf.h2:.4f}")


def test_sumstats_methods_agree():
    cfg = SumstatConfig(n_blocks=15, block_size=60, h2_true=0.4,
                        n_gwas=20000, n_ref=600, seed=2)
    data = simulate_sumstats(cfg)
    base = HEELSLikeBaseline().fit(data)
    dl = DLSumstatsREML(jackknife=False).fit(data)
    assert 0.0 < base.h2 < 1.0
    assert abs(base.h2 - dl.h2) < 1e-2, f"baseline={base.h2} vs DL={dl.h2}"
    print(f"[OK] sumstats: baseline={base.h2:.4f} DL={dl.h2:.4f}")


def test_stratified_enrichment():
    cfg = SumstatConfig(n_blocks=24, block_size=60, h2_true=0.4, n_gwas=20000,
                        n_ref=600, n_annotations=4, enrichment=4.0, seed=3)
    data = simulate_sumstats(cfg)
    dl = DLSumstatsREML(jackknife=False).fit(data)
    assert np.argmax(dl.enrichment) == 0, f"enrichment={dl.enrichment}"
    assert dl.enrichment[0] > 1.3, f"enriched annot not enriched: {dl.enrichment}"
    print(f"[OK] stratified enrichment={np.array2string(dl.enrichment, precision=2)}")


if __name__ == "__main__":
    np.random.seed(0)
    test_individual_methods_agree()
    test_sumstats_methods_agree()
    test_stratified_enrichment()
    print("\nAll smoke tests passed.")
