# DL-GREML — differentiable, matrix-free heritability estimation

A research/teaching prototype that reframes **GREML** SNP-heritability estimation as a
**differentiable-programming** problem — the same move physics-informed neural networks (PINNs) make
for PDEs: keep the governing objective (the REML log-likelihood), but replace the expensive `O(N³)`
solver with **autodiff + matrix-free, stochastic linear algebra + gradient descent**. It then shows
the *same* idea transfers to **GWAS summary statistics**, recovering the capabilities of HEELS / HDL /
sHDL / graphREML.

> Read [`METHODS.md`](METHODS.md) for the full write-up (GREML & AI-REML background, the PINN analogy,
> the HEELS/sHDL/graphREML comparison, pros/cons, and training advice). This README is the quickstart.

## TL;DR results (reproduced in `figures/`)

| Claim | Evidence (this repo, CPU) |
|---|---|
| Gradient descent solves the *exact* REML objective | DL-dense ≡ AI-REML to ~1e-4 (`fig1`) |
| The matrix-free DL solver pays **no statistical price** | unbiased; tracks AI-REML at **r≈0.98** over reps (`fig3`) |
| It **scales** where AI-REML can't | crossover ~N=1500; fits **N^1.0** vs AI-REML's **N^2.6** (`fig4`) |
| The N=50,000 pain point | extrapolation: **AI-REML ≈ 6 h vs DL ≈ 1 min**; dense GRM = **20 GB** (`fig4`) |
| Amortised inference works | NN `features→h²`, **r=0.97**, O(1) at test time (`fig5`) |
| Transfers to summary statistics | DL ≡ HEELS/HDL-like baseline (same h² & SE) (`fig6`) |
| Stratified enrichment (sHDL/graphREML-style) | recovers true enrichment with block-jackknife SEs (`fig7`) |

## What's here

```
dl_greml_individual.py   # Part 1&2: DL-GREML vs AI-REML on individual-level data
dl_greml_sumstats.py     # Part 3&4: DL-GREML vs HEELS/HDL-like on summary statistics
dl_greml_variational.py  # variational latent-field estimator (the literal PINN)
gpu_benchmark.py         # device-aware (CPU/CUDA) torch matrix-free solver + benchmark
plink_io.py              # PLINK .bed/.bim/.fam reader/writer + loaders for both pipelines
demo_plink.py            # end-to-end demo on real PLINK-format data
METHODS.md               # the conceptual report + training advice + references
tests/test_smoke.py      # fast end-to-end checks (no pytest needed)
figures/                 # generated plots (fig1..fig9)
requirements.txt
```

Both scripts are **self-contained and internally modular** (config dataclasses, a common estimator
interface, pluggable simulators/optimisers/visualisers, CLI). Example input data is generated *inside*
the code, so everything runs with no downloads.

## Install & run

```bash
pip install -r requirements.txt          # numpy scipy matplotlib torch (CPU is fine)

# Part 2 — individual-level: DL-GREML vs AI-REML
python dl_greml_individual.py --demo                 # 3-way comparison + figs 1,2
python dl_greml_individual.py --replications 20      # sampling distribution  (fig3)
python dl_greml_individual.py --scaling              # scaling + extrapolation (fig4)
python dl_greml_individual.py --amortized            # amortised NN estimator  (fig5)
python dl_greml_individual.py --all

# Part 4 — summary statistics: DL-GREML vs HEELS/HDL-like
python dl_greml_sumstats.py --demo                   # total h2 comparison      (fig6)
python dl_greml_sumstats.py --stratified             # enrichment, sHDL-style   (fig7)
python dl_greml_sumstats.py --all

# Variational latent-field estimator (the literal PINN) — bias-vs-rank study (fig8)
python dl_greml_variational.py --demo

# Device-aware GPU benchmark (CPU here; --device cuda / both on a GPU box) (fig9)
python gpu_benchmark.py --device cpu --n-list 500,1000,2000,3000
python gpu_benchmark.py --device both --n-list 2000,5000,10000,50000   # on CUDA

# Run on real PLINK data (synthetic fileset generated in-script; swap in your paths)
python demo_plink.py

# smoke tests (~seconds)
python tests/test_smoke.py
```

### Running on your own data (PLINK)

```python
from plink_io import dataset_from_plink, sumstatdata_from_plink, read_sumstats
from dl_greml_individual import MatrixFreeStochasticREML, OptConfig
from dl_greml_sumstats import DLSumstatsREML

# individual-level: a .bed/.bim/.fam prefix + a phenotype vector y (+ optional covars)
data = dataset_from_plink("mycohort", y, covariates=None, build_grm=False)
print(MatrixFreeStochasticREML(OptConfig()).fit(data).h2)

# summary statistics: a reference-panel .bed + a GWAS sumstats file (SNP, Z, N cols)
ss   = read_sumstats("trait.sumstats")
data = sumstatdata_from_plink("refpanel", ss, block_size=500)
print(DLSumstatsREML(jackknife=True).fit(data).h2)
```

Useful flags: `--n/--m/--h2` (individual cohort size & truth), `--blocks/--block-size/--n-gwas`
(summary-stat setup), `--seed`.

## The three "DL-GREML" estimators (individual level)

1. **`DenseDifferentiableREML`** — autodiff through a Cholesky; *proves* gradient descent recovers
   AI-REML and yields standard errors from the autodiff Hessian. (Still `O(N³)` — a validator, not the
   speedup.)
2. **`MatrixFreeStochasticREML`** — the scalable solver: Hutchinson trace estimators + warm-started
   conjugate gradients + Adam, never forming `A` or `V`. `O(N·M)` memory; the modern descendant of
   BOLT-REML / stochastic-Lanczos REML.
3. **`AmortizedNeuralREML`** — train once on simulations to learn `features(y,A) → h²`; O(1) inference.

On summary statistics, `DLSumstatsREML` optimises the HDL/HEELS Gaussian likelihood by autodiff, with a
**stratified** mode (one variance component per annotation → sHDL/graphREML-style enrichment) and
**block-jackknife** standard errors.

## Honest scope

This is a prototype for *education and research*, **not** a validated replacement for GCTA, HEELS, HDL,
or graphREML. The matrix-free/stochastic linear algebra is established prior art; the contribution here
is a clean differentiable framing, direct head-to-head comparisons, and an amortised variant. At small
`N`/`M` the classical solvers are simply faster — DL-GREML's value is **scale, GPU-readiness, autodiff
flexibility, and amortisation**. See `METHODS.md` for caveats (stochastic-gradient noise, SE
calibration, model misspecification, distribution shift for amortised models).
