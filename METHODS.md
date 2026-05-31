# DL-based GREML: from AI-REML to differentiable, matrix-free heritability estimation

This document is the conceptual companion to the two reference implementations in
this repository:

| File | What it does |
|---|---|
| `dl_greml_individual.py` | DL-GREML on **individual-level** data vs the classical **AI-REML** baseline (Part 1 & 2) |
| `dl_greml_sumstats.py`   | DL-GREML on **GWAS summary statistics** vs a **HEELS/HDL-family** baseline (Part 3 & 4) |

> **Honesty note.** The *matrix-free, stochastic* idea behind "DL-GREML" is **not new** — it is the
> autodiff-era repackaging of well-established methods (BOLT-REML, stochastic-Lanczos REML, and
> scalable Gaussian-process inference à la GPyTorch). What this repo contributes is a *clean
> differentiable-programming framing*, a *direct head-to-head* against the classical solvers, and an
> *amortised-inference* variant. It is a research/teaching prototype, **not** a validated replacement
> for GCTA, HEELS, HDL, or graphREML.

---

## Part 1 — GREML, AI-REML, and the "PINN" reframe

### 1.1 What GREML is and why it mattered

**GREML** (Genomic REstricted Maximum Likelihood), introduced by Yang et al. (2010, *Nat Genet*;
2011, *AJHG*, software **GCTA**), answers a question that twin studies could not settle directly:
*how much of the variation in a complex trait is tagged by common SNPs genome-wide?* It fits the
linear mixed model

```
y = X·b + g + e ,   g ~ N(0, A·σ²_g),   e ~ N(0, I·σ²_e)
```

where `A` is the **Genomic Relationship Matrix** (GRM), `A = W Wᵀ / M`, built from `M`
column-standardised genotypes `W`. SNP-heritability is `h² = σ²_g / (σ²_g + σ²_e)`.

Its **significance**:

- It showed that for height, ~45% of variance is captured by common SNPs even though individual
  GWAS hits explained <10% — reframing the "missing heritability" debate as *missing power*, not
  missing causality.
- It works on **unrelated** individuals (relatedness filtered to < 0.025), so the signal comes from
  genome-wide LD with causal variants, not shared family environment.
- It spawned a family: **GREML-LDMS** (partition by LD & MAF to remove bias), **bivariate GREML**
  (genetic correlation), region/partitioned GREML, and the summary-statistics descendants discussed
  in Part 3.

### 1.2 The computational engine: REML and **AI-REML**

The phenotypic covariance is `V = A·σ²_g + I·σ²_e`. REML maximises the *restricted* log-likelihood,
which integrates out the fixed effects so the variance-component estimates are (less) biased:

```
logL_R = −½ [ log|V| + log|XᵀV⁻¹X| + yᵀPy ] ,   P = V⁻¹ − V⁻¹X(XᵀV⁻¹X)⁻¹XᵀV⁻¹.
```

There is no closed form, so it is solved iteratively. The score (gradient) and information are

```
score_i  = −½ [ tr(P ∂V/∂θ_i) − yᵀP (∂V/∂θ_i) P y ]
AI_ij    =  ½  yᵀ P (∂V/∂θ_i) P (∂V/∂θ_j) P y          (Average Information)
θ ← θ + AI⁻¹ · score
```

**AI-REML** (Gilmour, Thompson & Cullis 1995; Madsen, Jensen, Meyer) uses the *average* of the
observed and expected Hessians (the "average information"). It avoids the expensive
`tr(P ∂V/∂θ_i ∂V/∂θ_j)` terms of full Newton and converges in **< 10 iterations**. It is the engine
in GCTA-GREML.

**Where it hurts.** Every AI-REML iteration must compute `log|V|` and solve systems with `V`. Done
exactly, that is a **Cholesky factorisation: O(N³) time and O(N²) memory**. Concretely:

| N | GRM storage (`N²·8 B`) | One O(N³) factorisation |
|---|---|---|
| 10,000 | 0.8 GB | seconds |
| 50,000 | **20 GB** | **~hours** (and re-done every iteration) |
| 500,000 | **2 TB** | infeasible |

This is exactly the wall you hit at **N = 50,000**: the matrix does not fit comfortably in RAM and
each iteration is enormous. (Our empirical scaling fit — see `figures/fig4_individual_scaling.png` —
extrapolates dense AI-REML to **~6 hours at N=50k** and **months at N=500k**.)

### 1.3 The PINN analogy — and where it is tight vs loose

**Physics-Informed Neural Networks** solve a PDE not by discretising space and inverting a big linear
system, but by (i) keeping the governing equation as a *residual loss* and (ii) replacing the classical
solver with a **differentiable function + gradient descent + autodiff**.

The analogy to REML is *about the solver, not the model*:

| PINN for PDEs | DL-GREML for REML |
|---|---|
| Governing equation = the PDE | Governing equation = the REML log-likelihood |
| Replace mesh/FD solve with NN + autodiff | Replace the O(N³) Cholesky with matrix-free CG + autodiff |
| Collocation-point residual minimisation | Stochastic-trace / Hutchinson estimation of `tr(P·)` and `log|V|` |
| GPU-parallel, mesh-free | GPU-parallel, matrix-free (only needs `x ↦ Vx`, which is `O(N·M)`) |

**Where the analogy is tight:** both keep the exact objective and swap an expensive direct solver for
a *matrix-free, autodiff, GPU-friendly, iterative* one. **Where it is loose:** a textbook PINN
parametrises an unknown high-dimensional *function* with a network; vanilla REML has only **two**
parameters (`σ²_g, σ²_e`), so it is "differentiable optimisation," not "a neural network." The literal
network shows up in two natural generalisations:

1. **Latent-field / variational** view: parametrise the random effects `g` (or per-SNP effects `u`)
   and optimise a variational ELBO — now you really have a learned field, with the prior playing the
   role of the "physics."
2. **Amortised inference** view: train a network `features(y, A) → ĥ²` on simulations, so test-time
   inference is a single forward pass (`AmortizedNeuralREML` in the code). This is the closest literal
   PINN-style "learn the operator" analogue.

### 1.4 Can DL solve GREML, and is it faster? Three concrete methods

The repo implements all three so you can run them head-to-head:

1. **Dense differentiable REML** (`DenseDifferentiableREML`). Write the exact `logL_R` as a PyTorch
   loss, factorise `V` with `torch.linalg.cholesky` (autodiff flows through it), and minimise with
   Adam + L-BFGS over `θ = softplus(ρ)`. **Purpose:** *prove* gradient descent recovers AI-REML — it
   matches to ~1e-4 in our demo — and get **standard errors for free** from the autodiff Hessian.
   **Not the speed win** (still O(N³) per step, and Adam needs more steps than AI-REML).

2. **Matrix-free stochastic REML** (`MatrixFreeStochasticREML`). *This is the scalable one.* It never
   forms `A` or `V`. The gradient (REML score) is estimated with **Hutchinson trace estimators**
   `tr(V⁻¹A) ≈ (1/k)Σ zⱼᵀV⁻¹Azⱼ` plus **conjugate-gradient** solves `V⁻¹b` (warm-started across
   iterations so they converge in a handful of steps), and `θ` is driven by Adam. Cost per iteration
   is **O(n_probes · cg_iters · N · M)** — linear in the data and GPU-friendly. This is the modern
   descendant of **BOLT-REML / stochastic-Lanczos REML**.

3. **Amortised neural estimator** (`AmortizedNeuralREML`). Train once on thousands of simulated
   cohorts to learn `summary-features → h²`; inference is then O(1).

**Measured result (this repo, CPU, 4 threads):**

- DL-dense **≡** AI-REML (h² identical to 4 dp), confirming correctness.
- DL matrix-free is **unbiased** and tracks AI-REML per-replicate at **r ≈ 0.98**, with the same
  sampling variance — *no statistical price*.
- Crossover at **N ≈ 1,500**; by N=3,000 matrix-free is ~5× faster; extrapolation: **AI-REML ~6 h vs
  matrix-free ~80 s at N=50,000**.

### 1.5 Advantages and disadvantages of DL-based GREML

**Advantages**

- **Scaling.** O(N²)-ish matrix-free iterations and O(N·M) memory instead of O(N³)/O(N²) — the whole
  point at N=50k–500k. Runs on GPU with no new math.
- **Differentiable & composable.** Autodiff gives gradients (and Hessians → SEs) for free, even as you
  add components (multiple GRMs, GxE, dominance, fixed effects, non-Gaussian links) — no hand-derived
  AI matrix per model.
- **Flexible objectives.** Easy to add priors/penalties, multiple variance components, or swap the
  Gaussian likelihood — the "model zoo" becomes a config change.
- **Amortisation.** Pretrain once, infer in milliseconds across thousands of traits/regions.

**Disadvantages / caveats**

- **Stochastic noise.** Hutchinson/CG inject Monte-Carlo error into the gradient; you need enough
  probes (and tricks: fixed probes, control variates, tail-averaging) or estimates wobble.
- **Tuning burden.** Learning rate, probe count, CG tolerance, convergence rule — AI-REML has none of
  these and converges in <10 deterministic steps; at *small* N it simply wins.
- **Standard errors.** AI-REML hands you `AI⁻¹` directly. Matrix-free SEs need stochastic estimation of
  the information or a (block) jackknife — extra work and variance.
- **Amortised models** inherit all of simulation-based inference's risks: **distribution shift** (a
  test trait outside the training prior gives a confident wrong answer), no exact likelihood, and
  calibration must be checked.
- **Not a free lunch on accuracy.** It targets the *same* optimum as REML; it cannot be *more* accurate
  than REML on a correctly specified model — only faster/larger-scale.

---

## Part 3 — HEELS, sHDL, and graphREML (the summary-statistics likelihood family)

All three estimate heritability from **GWAS summary statistics + LD**, all are **likelihood-based**
(more efficient/powerful than moment-based LDSC/S-LDSC), and all confront the same bottleneck — the LD
matrix `R` — which they tame in different ways. They are the natural targets for the DL reframe in
Part 4, because each maximises a **structured Gaussian likelihood** in `R`.

### The shared generative model

Under the infinitesimal model, within an LD block:
`β̂ = R·β + ε`, `β ~ N(0, (h²/M) I)`, `ε ~ N(0, σ²_e R)`, giving

```
β̂ ~ N( 0,  (h²/M)·R²  +  σ²_e·R )         (the "summary-statistics REML" likelihood)
```

— again two variance components on two known matrices, exactly like individual-level GREML.

### Side-by-side

| | **HEELS** | **sHDL** (stratified HDL) | **graphREML** |
|---|---|---|---|
| Paper | Li, Mazumder & Lin, *Nat Commun* 2023 | extends HDL (Ning, Pawitan & Shen, *Nat Genet* 2020); sHDL 2024 | Li … O'Connor, *medRxiv* 2024 |
| Primary target | **Local** h² (per region) | **Stratified** h² **enrichment** by annotation | **Partitioned** h² & **enrichment** by annotation |
| Inference | REML-score equations via a transformed **Henderson** fixed-point | Full **likelihood** on eigen-decomposed LD blocks | **Likelihood** + Newton, block **jackknife** SEs |
| LD representation | Empirical `R` as **low-rank + banded** (cheap storage/solve) | **Eigendecomposition** of LD blocks (the diagonalising trick) | **LDGM precision matrices** (sparse `R⁻¹` from genealogies) |
| Why it's good | ~**92%+** of REML's efficiency from summary stats; 3× / 7× less variable than GRE / LDSC | **1.4–7.4×** more efficient than S-LDSC; less biased; handles continuous & binary annotations | **2.5×** more significant enrichments than S-LDSC; well-calibrated; scales genome-wide via sparsity |
| Software | `huilisabrina/HEELS` (Python) | `now2014/sHDL` (R) | `huilisabrina/graphREML` (MATLAB/Python) |

### The one idea that unifies them (and connects to DL-GREML)

The expensive object is `log|Σ|` and `Σ⁻¹` where `Σ` is built from `R`. Each method makes that cheap:

- **HEELS** → `R ≈ low-rank + banded` ⇒ Woodbury/banded solves.
- **HDL/sHDL** → `R = UΛUᵀ` per block ⇒ the likelihood **diagonalises** (a sum of 1-D Gaussians).
- **graphREML** → `R⁻¹` is **sparse** (an LDGM), so the *precision*-form likelihood and its score use
  sparse matrix–vector products.

Every one of these is a *matrix-free or structure-exploiting* solve — i.e. **the same trick** that
makes DL-GREML scale on individual data. That is precisely why DL-GREML transfers to summary
statistics (Part 4): pick the structure (eigenbasis here), write the Gaussian NLL, and let autodiff +
a gradient optimiser do the rest, with **stratification = just more variance components** and
**block-jackknife** for SEs — recovering the sHDL/graphREML capability set.

---

## Part 2 & 4 — how to *train* a DL-based GREML (practical advice)

These are the settings that made the implementations here behave:

1. **Reparametrise to enforce positivity.** Optimise `σ² = softplus(ρ)` (or `exp`), never raw `σ²`.
   It removes the positivity constraint and conditions the landscape.
2. **Work in double precision.** Variance-component likelihoods are ill-conditioned; `float32`
   silently biases `log|V|`. Use `float64` for the solver (you can keep matvecs in `float32` on GPU
   with care).
3. **Warm-start the CG/linear solves.** `θ` moves slowly between optimiser steps, so initialising CG
   at the previous solution cuts inner iterations ~10×. This single change made our matrix-free solver
   beat AI-REML *even at N=1,500*.
4. **Control trace-estimator variance.** Use **fixed Hutchinson probes** for a smooth (fixed-sample)
   objective, enough probes (16–100; more for partitioning), Rademacher (±1) vectors, and consider
   control variates. Use **Polyak/tail averaging** of the last ~25% of iterates for the point estimate.
5. **Pick a noise-aware convergence rule.** A stochastic gradient never hits `‖score‖ < 1e-7`. Stop on
   the **stabilised moving average of `h²`**, with a **minimum iteration count** so you never stop in a
   transient.
6. **Project out fixed effects properly.** Residualising on the *intercept only* while covariates carry
   real variance biases `h²` **downward** (we reproduced exactly this bug). Project on the full `X`
   (`y ← (I − X(XᵀX)⁻¹Xᵀ)y`) or use the REML `P`-operator.
7. **Two-stage optimisation.** A short Adam warm-up to get into the basin, then **L-BFGS** (or a few
   Newton/AI steps) to polish to a crisp optimum — best of both worlds.
8. **Get SEs deliberately.** Autodiff Hessian (dense) or **block jackknife over LD blocks**
   (summary-stats / partitioning) — the latter is what S-LDSC/graphREML use and what we implement.
9. **For amortised models, guard the prior.** Train over a *wide* `h²`/architecture range, standardise
   features, and **report when a test case falls outside the training distribution** — SBI fails
   silently otherwise.

---

## Part 5 — extensions: the variational PINN, GPU, and PLINK

### 5.1 Variational / latent-field estimator — the *literal* PINN (`dl_greml_variational.py`)

Where Parts 2 & 4 keep only the two variance components as parameters, here we
**parametrise the latent field itself** — the per-SNP effects `u` — exactly as a PINN
parametrises the unknown PDE solution. With model `y = Xb + Wu + e`, `u ~ N(0,σ_g²I)`,
a Gaussian posterior `q(u)=N(m,Σ)` gives a closed-form, fully differentiable, matrix-free ELBO

```
loss = -ELBO = [data-fit term: -1/2σ_e² E_q‖y-Xb-Wu‖²]  +  [KL(q‖prior): the "physics"]
```

minimised by Adam over `{m, Σ, b, σ_g², σ_e²}`. Heritability falls out of the learned
variance components. This is the most faithful PINN analogue: a parametrised field + a
physics-informed (likelihood + prior) loss.

**Honest result (fig8):** with a **mean-field** `Σ=diag(d²)`, this **underestimates h²**
(by ~0.1 when M≲N, severely when M≫N) — the well-known *VI heritability bias*: mean-field
ignores the posterior correlations among effects induced by the data. Enriching the posterior
to `Σ = diag(d²) + BBᵀ` (rank `k`) **monotonically shrinks the bias toward the exact AI-REML
value** as `k` grows (measured: gap −0.114 → −0.097 → −0.079 → −0.070 for k=0,32,128,256;
full unbiasedness needs `k≈min(N,M)`, where the ELBO becomes tight and equals REML).

**Lesson:** the latent-field PINN is elegant and is the right tool when you actually want the
*effects* (BLUP / fine-mapping), but for *heritability* the **marginal/collapsed** formulation of
Parts 2 & 4 — which integrates the field out analytically — is preferred precisely because it
sidesteps this bias. Same governing equation, smarter solver.

### 5.2 GPU path (`gpu_benchmark.py`)

The matrix-free solver only needs `x ↦ Vx = σ_g² W(Wᵀx) + σ_e² x`, an `O(NM)` matmul, so it maps
onto a GPU with **no algorithmic change**. `TorchMatrixFreeREML` is the device-agnostic torch
version (identical math to the numpy solver); `--device cuda` (or `both`) runs/benchmarks on the GPU
and falls back to CPU with a warning if none is present. On a GPU the `Wᵀx`/`Wx` products and the
batched CG dominate and parallelise extremely well, which is where the N=50k–500k regime becomes
routine.

### 5.3 Real data via PLINK (`plink_io.py`, `demo_plink.py`)

A dependency-free PLINK1 `.bed/.bim/.fam` reader/writer (exact round-trip, missing-genotype aware)
plus two loaders: `dataset_from_plink(...)` builds a `Dataset` (standardised genotypes → GRM
convention) for the individual-level pipeline, and `sumstatdata_from_plink(...)` builds per-block LD
`R` from a reference panel and aligns GWAS Z-scores (converted to `β̂ = Z/√N`) for the
summary-statistics pipeline. `demo_plink.py` runs both end-to-end on a synthetic fileset; swap the
prefixes for your own PLINK/sumstats paths. (Note: summary-stat estimates attenuate with finite
reference-panel size — use a large, ancestry-matched panel, exactly as HEELS/HDL/graphREML require.)

## References (verified)

- GREML / GCTA: Yang et al., *Nat Genet* 2010; *AJHG* 2011.
- AI-REML: Gilmour, Thompson & Cullis 1995; Madsen & Jensen; Meyer (avg-information REML).
- Matrix-free / stochastic REML precedent: Loh et al. **BOLT-REML/BOLT-LMM** (*Nat Genet* 2015);
  "Stochastic Lanczos estimation of genomic variance components" (*BMC Bioinformatics* 2019).
- Scalable GP linear algebra: Gardner et al., **GPyTorch / BBMM** (*NeurIPS* 2018); Hutchinson trace
  estimator; stochastic Lanczos quadrature for `log|·|` (Ubaru, Chen & Saad 2017).
- **HEELS**: Li, Mazumder & Lin, *Nat Commun* 2023 — <https://www.nature.com/articles/s41467-023-43565-9>
- **HDL / sHDL**: Ning, Pawitan & Shen, *Nat Genet* 2020 — <https://www.nature.com/articles/s41588-020-0653-y>;
  sHDL: <https://now2014.github.io/sHDL/>
- **graphREML / LDGM**: Li … O'Connor, *medRxiv* 2024 —
  <https://www.medrxiv.org/content/10.1101/2024.11.04.24316716v1>; LDGM: Nowbandegani, Wohns … O'Connor,
  *Nat Genet* 2023.
