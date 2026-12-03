# Fast fitting with a moving Wcut

The subsequent [GENIE-compatible fit](GENIE_COMPATIBLE_FIT.md) adds hard
arithmetic-domain constraints and runs a fresh nominal-G21 descent with passing
native endpoint checks. The earlier failed endpoint below is retained as history.

The prepared C12 fit can now integrate through the RES and DIS boundaries.
The old Wcut >= 1.69 GeV example restriction is removed in
[`xml-fit-moving-cut.json`](../../config/xml-fit-moving-cut.json). Its lower bound
is the native cached-join construction threshold, nudged to the next
representable number; there is no additional upper fit bound.

## Numerical construction

With the fixed nuclear/PDF/resonance inputs of the eleven-control selection,
integrate the native kernels over nuclear momentum and azimuth to obtain:

- Four RES basis densities in physical W, corresponding to the exact powers
  (Omega, 1, Omega^-1, Omega^-2), with the common Mv factor outside the integral.
- One bare DIS density per nucleon species in reconstructed Wo, including the
  physical-W to Wo Jacobian. This distinction matches the scanner's outer join.

For each species the DIS prediction has the form

```
DIS(c) = scale * [nrb * integral_to_c density(u) * S(u; c) du
                         + integral_from_c density(u) du]
```

where `c = Wcut` and `S` is the native cached joining spline. Its derivative
includes both `(nrb*S(c;c)-1)*density(c)` and the integral of `nrb*dS/dc`.
The RES derivative similarly evaluates its density at the moving upper limit.
AGKY controls rebuild the spline inside AD. The small native p=0 atoms are
retained separately; equality of a nonzero atom's W/Wo with the cut is rejected
because an ordinary point derivative does not exist there.

The densities are represented by local Gaussian quadrature polynomials sampled
from the native physics kernels. Their antiderivatives permit partial-panel
integration. This is a numerical integration discretization with independent
order checks, not a fit to scanner spectra or an emulator over tuning knobs.
Nuclear histogram edges and moving polar-support roots are resolved in the
inner momentum integration. The physical DIS pion floor is split in momentum,
and its images at histogram edges and support intersections become Wo panel
boundaries. RES panels split at configured resonance caps.

DIS contraction integrates the product of the density polynomial and native
cubic spline exactly on their union of intervals, using a sufficient Gaussian
order. Both polynomials are evaluated in local coordinates. An initial global
cubic-moment formulation suffered cancellation at low Wcut; it is superseded.
The native spline's linear interpolation next to zero endpoints is retained,
and its nonnegative-clamp certificate remains live.

## Parameter scope and preparation

The generic planner selects `gaussian_cut_measure` when the requested Wcut
domain crosses support and all free controls belong to the reviewed factorized
subset: original eight controls, supported AGKY coefficients and the external
C12 removal-energy shift. QE/MEC use the existing tensor evaluation, including
the live MEC coordinate shift. Other XML selections continue through the
general moving-boundary fold; nuclear/PDF/resonance-shape dependencies are never
silently frozen when selected for fitting.

The ordinary `inference.preparation.prepare` API supports the new route and
checkpointed preparation. `cut_settings` supplies two independent numerical
settings; defaults are momentum order 4/8, density order 6/10, maximum regular
panel width 0.01/0.005 GeV, azimuth order 8/12 and BW normalization order 256.
Extra physical partitions are included at both levels.

The experiment's first preparation was retained. The low-cut check identified
insufficient DIS pion-threshold partitioning; only DIS was reintegrated, while
hashed RES measures and atoms were reused. Source archives and receipts record
this component-level migration. Later changes to spline contraction were
consumer-only: the loader checks the archived source hash and equality of every
module AST node outside `joined` before reusing the native quadrature.

## Reproduce

Run from the repository root. External assets and data are inherited from the
hash-verified earlier benchmark identity; native GENIE is needed only for the
independent scanner comparison, not for preparation or fitting.

```bash
.venv/bin/python -u scripts/prepare_cut_fit.py \
  --seed out/fit-optimization-2026-10-30/trial-v5 \
  --out out/cut-preparation-new

.venv/bin/python -u scripts/check_cut_fit.py \
  --preparation out/cut-preparation-new --spec config/xml-fit-moving-cut.json \
  --out out/cut-checks-new

.venv/bin/python -u scripts/run_cut_fit.py \
  --preparation out/cut-preparation-new --spec config/xml-fit-moving-cut.json \
  --start-from audit/xml-descent-2026-10-30/expanded-v2 \
  --out out/cut-fit-new --steps 500
```

Preparation saves each point and prints progress. Fit history contains every
accepted parameter vector, gradient, loss and line-search timing; rerunning
with identical inputs resumes it. The default optimizer is bounded L-BFGS with
Armijo backtracking and a steepest-descent fallback. Curvature pairs are
reconstructed deterministically from saved history. `--optimizer gradient`
selects the earlier projected-gradient method. Neither optimizer differentiates
through GENIE or estimates optimization gradients by finite differences.

The scientific contract remains 250 central-angle point predictions against
the four Sealock spectra, diagonal random errors, no priors and no fitted
normalization nuisances. Independent quadrature must pass for values and every
scaled derivative at validation checkpoints. Finite differences are validation
only. Finite-bin/acceptance integration, covariance and synthetic closure remain
separate work.

## Native branches and physical constraints

Native cached joining is piecewise smooth, not globally differentiable. Its
300 sampling knots move with Wcut; crossing an integer multiplicity threshold
can change a knot value discontinuously. A continuation reached such an event
at 1.787552754553398 GeV. A central finite difference then correctly failed.
The failed checkpoint is retained. The driver now steps within the current
smooth interval, explicitly probes adjacent intervals at its edges, and resets
L-BFGS curvature after a decreasing branch crossing. It preserves the native
jump rather than smoothing it. Gradient checks use feasible one-sided stencils
at branch edges. This local search does not guarantee a global optimum.

The native positive KNO mean is enforced as a half-space constraint in scaled
XML coordinates, alongside the existing fit bounds. Projection handles both
alpha and beta being free and leaves unrelated directions available for
descent. The strict positive boundary has a numerical interior margin of 1e-12;
this is not a statistical prior. The final neutron mean reaches that constraint.
Shared-panel dof use the Jacobian restricted to the tangent space of active
constraints and are explicitly a conditional local-linear approximation.

## Results on 2026-10-30

The [evidence snapshot](../../audit/moving-cut-2026-10-30/README.md) separates the
final checks, historical failures, continuation stages and native comparisons.
Measurements are CPU/x64 on the Apple M5 Pro, JAX 0.12.0.1.

| Check | Result |
| --- | --- |
| 250 points, all 11 scaled derivatives, nine cuts from 1.1 to 1.7 GeV | Pass |
| Worst independent-refinement value difference | 0.000085 of a data random error |
| Worst independent-refinement scaled-derivative difference | 0.001624 of a data random error; budget 0.02 |
| Worst Wcut finite-difference discrepancy over those cuts | 0.000000261 of a data random error |
| Native RES/DIS comparisons: three points at Wcut 1.69, 1.6, 1.4; NRB=1.2 | Worst RES 0.06492%, DIS 0.01041% |
| Final whole-loss finite differences for all 11 controls | Pass; maximum absolute error 4.51e-10 |
| Focused regression suite | 28 passed, 56.23 s |
| Benchmark dependency/prior rejection regression | 1 passed, 0.19 s |

The native comparison is component-wise against the independently integrated
scanner-reference adapter, with its existing locked GENIE libraries, XML,
source and binary identity. It is not a nine-point global accuracy guarantee.
The original exact prepared route agrees at nominal parameters; the generic
planner route was also exercised at Wcut 1.69, 1.6, 1.3 and 3.0 GeV.
The specialized benchmark rejects free controls outside its prepared set and
rejects requested priors instead of silently ignoring them; broader selections
and priors belong in the generic fitting API. A zero-step continuation
revalidates the unchanged final endpoint with these additional guards.

| Measured cost | Result |
| --- | --- |
| Hot scalar loss and all 11 gradients | 28--29 ms |
| Final 250-step continuation including periodic refinement | 37.01 s |
| Work inside accepted steps in that continuation | 24.62 s |
| Loading/assembling verified prepared plans | 0.69 s |
| Final-run compilation | 5.43 s, with a compilation cache |
| Two prepared plans together | 351.6 MiB, previously about 7.48 GiB |
| Process peak RSS | 5.14 GiB |

Preparation remains a separate, resumable cost. The original 500 per-point
receipts sum to 399.55 s of measured preparation work; the subsequent DIS-only
refinement receipts sum to 567.39 s. These are two development passes, not a
measured fresh one-pass setup time. Current fresh preparation includes the DIS
partitions directly. Hot timings exclude preparation, loading and compilation.

Starting from the earlier Wcut-bounded eleven-control endpoint, the continued
diagnostic improves chi2/N from 3.46134 to 2.77387. It crosses the old bound,
visits Wcut=1.61405 GeV, and ends at 1.79015 GeV as the other controls change.
The plotted 582 steps concatenate the previous 250-step run and continuations
of 50, 32 and 250 steps, preserving stage boundaries and history hashes. The
32-step continuation stopped on its failed central-difference check; the next
stage resumed that checkpoint using the explicit native-branch treatment.

Final chi2 is 693.4671; the conditional effective dof is 241, giving chi2/nu
= 2.87746. Every data panel includes chi2, its allocated nu_eff and the ratio.
The last stage stopped at its step budget, with projected gradient norm about
0.073. This is not a convergence claim. DIS/NRB remain degenerate through their
product at the final cut; the tests demonstrate that this degeneracy can be
lifted when the cut divides the sampled DIS support.

## Endpoint limitation: native KNO overflow

**The fitted endpoint is not validated as a GENIE tune.** With the fitted
KNO-Beta-vn=0.5055881295, the native cached joining factors become NaN and the
reference process reports a nonfinite result (exit -11). Its direct Levy
calculation uses `exp(-c)*pow(c,x)/Gamma(x)` in
`AGKYLowW2019.cxx:669`. At a sampled W=1.221007139 GeV, the tiny positive
multiplicity mean gives x about 3649 and log(Gamma(x)) about 26281, far beyond
double-precision range. The independent implementation already uses normalized
log probabilities and remains finite. That stable evaluation predates this
moving-boundary work; native failure must not be hidden as agreement.

Restoring **only** KNO-Beta-vn to 1.42, keeping the other fitted controls,
restores finite native results at the same three comparison points. Maximum
RES/DIS disagreement is then 0.00587%/0.00666%. This isolates the numerical
failure; it does not validate the original endpoint. No arbitrary beta bound
was added to hide it, and no GENIE or scanner source was modified.

Before exporting an accepted tune, resolve and validate native KNO numerical
stability, then repeat the endpoint check. Extending fit selections still uses
the dependency planner; these timings are not claimed for every XML control.

- [Four spectra and per-panel chi2/dof](../../output/pdf/moving-cut-2026-10-30/four-spectra.pdf)
- [Chi-square history](../../output/pdf/moving-cut-2026-10-30/chi2-history.pdf)
- [Parameter history](../../output/pdf/moving-cut-2026-10-30/parameter-history.pdf)
