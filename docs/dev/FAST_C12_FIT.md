# Prepared differentiable C12 fit

The [moving-Wcut extension](MOVING_WCUT_FIT.md) handles selections whose search
domain crosses nuclear support. This report retains the original exact
factorization and its restricted domain as a separate preparation route.

This is an exact algebraic specialization of the implemented G21 physics to a
specified fit subset, with controlled numerical quadrature. It does not train an
emulator or fit a response surface to scanner outputs. The general 100-input
C12 interface remains available and retains moving-boundary derivatives.

## What is reused

The eight controls are the student's DIS, NRB, RES, QE and MEC scales, RES Mv,
RES Omega, and Wcut. All other parameters and external tensors/PDFs are explicit
fixed inputs for this particular fit. A different selection must use the general
observable or a separately derived specialization; changing a fixed input
requires preparing its physics again.

The later [XML fit planner](XML_PARAMETER_CATALOGUE.md) adds a generic
specification and dependency-based route selection. It extends this exact
strategy to live AGKY multiplicity controls and external MEC removal energy;
other supported XML selections use the general fold. The timing and 50-step
results below remain specific to the original eight-control benchmark.
The subsequent [eleven-control descent](XML_DESCENT.md) adds a matched
250-step comparison, projected bounds and explicit active-bound dof diagnostics.

RES amplitudes are homogeneous in the common vector form factor. At fixed
laboratory Q2 their sum factors into `(1 + Q2/Mv^2)^-4` and four coefficients
multiplying `(Omega, 1, Omega^-1, Omega^-2)`. Nuclear integration acts directly on
those coefficients. A positivity check ensures that native per-resonance
clipping does not invalidate this algebra. The general kernel also now computes
18 scalar amplitudes directly instead of forming an 18-by-18 array and selecting
its diagonal. Masses, widths, normalization and the other inputs remain live in
that general kernel.

DIS preparation retains the bare physics weights and reconstructed Wo at every
quadrature node. Every fit evaluation rebuilds all 300 native join-spline knots,
values and coefficients from the active Wcut. Weighted prefix moments, stored every 16 nodes with an exact short remainder sum,
sum that cubic spline over the saved quadrature nodes exactly, avoiding a repeated loop
over millions of nodes. Matching values and derivatives across spline intervals
cancel the artificial node-allocation boundaries. Native spline topology changes
still exist; this is not a smooth replacement of the GENIE cache. A live check
of polynomial extrema rejects a spline if its nonnegative clamp would become
active, instead of integrating an unclipped polynomial silently.

## Domain and numerical acceptance

For this specialization, Wcut must exceed a conservative analytic upper bound
on both physical W and reconstructed Wo throughout native nuclear support.
This proves that neither physical sharp join intersects the integration domain.
Wcut still changes the native DIS spline. The four-spectrum bound is about
1.686636 GeV. A step that leaves the domain returns invalid, so line search
cannot accidentally omit a physical boundary derivative. The prefix encoding
also requires the spline knots in (0, 3) GeV, hence Wcut below 2.9 GeV.
For crossing fits use the general moving-boundary implementation.

Two independently prepared quadrature orders, (4,48,8) and (6,96,12) in
momentum/W/azimuth with 256-node normalization, are compared for every component
and all eight derivatives, at the nominal point, two displaced parameter
vectors, every five accepted steps, and the endpoint. The diagnostic budget is
0.02 times each tabulated random error, for both values and derivatives scaled
by the fit-coordinate scales. This is an empirical refinement test, not a
rigorous error bound or an experimental covariance model. A failed comparison
stops the fit. The earlier 12/24 W-node attempt failed derivative refinement and
was retained; its apparently stable cross sections did not authorize a descent.

The coordinate scales `(0.1, 0.1, 0.1, 0.084, 0.105, 0.17, 0.1, 0.5)` are
conditioning choices, not Gaussian priors or the student's one-sigma boxes.
The driver uses backtracking gradient descent, positive physical controls and
the prepared-domain constraint. It saves each accepted step. DIS and NRB appear
only as their product in this domain and cannot be separately identified.

## Reproduce

External data and physics assets are not redistributed. Extract the 250 points
from a local copy of the QES archive's `12C.dat`:

```bash
python3 scripts/extract_sealock_benchmark.py /path/to/12C.dat out/sealock.csv
.venv/bin/python scripts/benchmark_sealock_fit.py \
  --data out/sealock.csv \
  --tensor-dir /path/to/genie/data/evgen/hadron_tensors/crpa_susav2 \
  --pdf /path/to/genie/data/evgen/pdfs/GRV98lo_patched.LHgrid \
  --out out/sealock-fit --steps 50
```

Run from the repository root. Identical reruns verify per-point hashes and resume
saved progress. `--reuse-quadrature-from` permits reuse of matching orders in a
previous run, after checking data, assets, parameters and preparation source.
Only the downstream prefix summation module may differ; it cannot alter the
saved quadrature nodes or weights. Each run records its full source identity.
Failed or interrupted outputs remain inspectable.

Render saved predictions without repeating physics:

```bash
uv run --no-project --with matplotlib==3.11.2 python scripts/plot_sealock_fit.py \
  out/sealock-fit --out output/pdf/sealock-fit
```

The objective is the mean squared residual of point predictions against the
four Sealock spectra at 37.5 degrees, using their tabulated random errors.
Predictions in nb/(GeV unit cosine) are divided by `2*pi`; plots additionally
divide by 1000 for microbarn/(sr GeV). No correlated errors, priors or normalization
nuisances were inferred. Documented bin/acceptance definitions, runtime/objective, experimental covariance
and synthetic closure remain prerequisites for interpreting
this as a validated physics tune. Tensor-internal physics remains outside the
implemented fixed-table contract.

## Recorded trial

The [2026-10-30 benchmark](../../audit/fit-c12-2026-10-30/README.md) completed 50 steps:
chi2/N 10.912565 -> 4.534915, 1.97 seconds including periodic checks after
preparation, with a 7.60 ms median full loss/gradient call on the M5 Pro CPU.
The two physics preparations took 509 seconds combined, excluding I/O/assembly;
loading and streaming their saved checkpoints took 38 seconds in the final rerun.
The prepared plans occupy 7.48 GiB and that rerun peaked at 11.71 GiB RSS.
These costs and the limited eight-control domain must accompany the timing.

The residual Jacobian confirms the DIS/NRB product degeneracy. The run stops at
50 steps and does not claim convergence or reproduce the student's statistical
analysis. The 80-test suite, fresh scanner comparisons, rejected lower-order
attempts, periodic refinement, full-loss finite differences and inspected plots
are retained with the benchmark.

Validate the saved scalar-loss gradient independently:

```bash
.venv/bin/python scripts/validate_prepared_fit.py out/sealock-fit
```

## Fit-quality boxes

Comparison panels now show chi-square, effective dof and their ratio. For this
joint fit, form the whitened residual Jacobian J at the plotted parameters,
retain its identifiable singular directions (relative threshold 1e-10), and
allocate `nu_g = N_g - trace(H_gg)` with `H = J J^+`. The panel allocations sum
to global `N - rank(J) = 250 - 7 = 243`. This is a local-linear approximation
with the recorded diagonal random errors; it is not a p-value or convergence
claim. Priors, active constraints or a different covariance need their own
appropriate diagnostic.

The benchmark driver saves `fit-quality.json` and the weighted residual Jacobian
for future runs. For an existing run, reuse the saved quadrature without fitting:

```bash
.venv/bin/python scripts/export_fit_quality.py out/sealock-fit \
  --output out/sealock-fit/fit-quality.json
```

The plotter reads that file by default, or accepts `--quality PATH`. It checks
that the diagnostics match the plotted residuals. The updated existing plots
are in [this PDF](../../output/pdf/sealock-2026-10-30-fit-quality/four-spectra.pdf).
