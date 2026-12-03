# Next optimization round: change the integration representation

The authorized local work is implemented in
[LOCAL_STRUCTURAL_OPTIMIZATION.md](LOCAL_STRUCTURAL_OPTIMIZATION.md): fused
geometry, angular contraction, qualified RES primitives, experimental x-ordered
DIS, optional adaptive rules and a damped least-squares optimizer. The user
excluded accelerator/custom-kernel work, which remains unstarted. The subsecond
full-dataset target below remains an open target; it is not a measured result.

The objective is subsecond full-dataset loss/gradient evaluation with all 36
XML controls available and the current GENIE compatibility constraints intact.
This is an engineering target, not a measured or promised speedup. The baseline
is commit 5e4eb9c: 11.03 s median accepted step on the M5 Pro with three workers.
Changing hardware must be reported separately from improvements on that CPU.

## Evidence refreshed for this plan

The [new profile](../../audit/next-optimization-plan-2026-10-30/README.md) uses the
optimized endpoint, eight points spanning the spectra, two warm repetitions,
synchronization and no response-cache hits. Serial component attribution:

| Work | Share of sampled elapsed time |
|---|---:|
| RES kernel and derivatives | 39.3% |
| DIS kernel and derivatives | 25.2% |
| Boundaries, geometry and geometry derivatives | 23.4% |
| Host topology selection | 5.1% |
| Atom and remaining overhead | 7.0% |

These are sampled serial fractions, not a whole-fit three-worker profile.
The current full endpoint still uses about 14.9 million nonpadding (p,W) nodes,
before azimuth integration and resonance sums. Further host-only work has
limited headroom. The kernels already use reverse-mode differentiation; there
is no justification for predicting a 36x gain from switching to scalar-loss AD.

## 1. Fuse geometry differentiation with kernel differentiation

Replace the explicit `geometry_jac` array and NumPy `einsum` with a compiled
vector-Jacobian product. Current geometry carries eight derivative columns for
every momentum, W and weight coordinate. The kernel supplies the cotangent;
contract it through geometry directly, keeping moving endpoints and weights
live. Prototype one component/point, then retain the implementation only if
both memory traffic and wall time improve. The derivative arrays span roughly
2.9 GB of unpadded entries across a complete evaluation, although they are
processed in chunks rather than retained simultaneously.

Keep nodes, adjoints and reductions inside compiled functions. Batch points
with similar panel counts into bounded blocks; use a small shape family and
explicit padding masks. Use a scalar-loss path for ordinary steps and retain
the full component Jacobian for validation and dof diagnostics. Move point
checkpoint I/O outside the compiled calculation while retaining restartability.
Topology indices can be reused only under a verified validity condition;
endpoint coordinates and derivatives must always be recomputed. See the JAX
[VJP documentation](https://docs.jax.dev/en/latest/301/cookbook.html).

## 2. Factor the angular algebra before changing quadrature

At fixed (p,W), RES's energy dependence is quadratic in 1/E*. DIS also has
this form on an interior branch where its x/y clamps are inactive. Both folds
multiply by the same finite-electron-mass boost Jacobian. Derive the few angular
moments of sqrt(E*^2-me^2)/E*^k, k=0,1,2, over the allowed azimuth interval.
Contract these moments with the hadronic coefficients, retaining the actual
lower angular boundary, electron mass and any positivity/clamp branches.

First use the existing 4/6-point angular quadrature for these moments, giving
an algebraic comparison against current results. Then investigate analytic or
special-function primitives if worthwhile. Inspect lowered compiler code:
JAX may already hoist angle-independent PDF work, so source nesting alone is
not evidence of four repeated PDF interpolations. Count executed work and
measure the fused forward/backward kernels before assigning a benefit.

## 3. Replace repeated RES integration with cumulative physics integrals

For the current XML scope, resonance masses/physical widths, nuclear masses
and density-shape parameters are fixed. The live RES controls enter through
overall scale, the exact Mv/Omega basis, width-limit normalizations, upper W
limits and the native-bin weights controlled by R0. Consequently the continuous
RES contribution can be organized schematically as

\[
\sigma_i^{RES}=\frac{s_{RES}}{(1+Q_i^2/M_v^2)^4}
\sum_{b,r,k}P_b(R_0)\Omega^{q_k}
\frac{C_{ibrk}(U_r)}{N_r(\mathbf n)},\qquad
U_r=\min(W_{cut},M_r+\Gamma_r\min(n_{I(r)},n_{general})).
\]

Here b also includes nucleon species; q=(1,0,-1,-2). The cumulative integrals
C contain parameter-independent physics and nuclear kinematics. Native width
normalizations N and the upper limits U remain live. The tiny p=0 atom is a
separate exact term, including its discontinuities. The derivative of C at its
upper limit supplies the moving-boundary term.

This factorization is algebraic; evaluating a precomputed primitive by
interpolation introduces numerical error and is not automatically exact.
Prototype one resonance and one spectrum, checking both C and dC/dU against
direct integration. Use adaptive pieces split at genuine features and retain
the direct fold as a reference/fallback. Check memory before building any
bin-by-resonance-by-spectrum-by-W tensor: exploit support, sparse basis entries
and shared coefficients, and measure preparation cost and amortization.

Preparation must declare its fixed dependencies. If a future XML catalogue
adds a varying mass/width/density-shape input, invalidate that preparation or
use the general path. Every one of the present 36 controls remains available.

## 4. Reorganize DIS around its structure functions

The expensive BY/PDF dependence enters F1, F2 and F5 as functions of (x,Q2),
while each measured point has fixed Q2. Change the integration order/variables
to expose that structure: compute live structure functions on a shared x rule
and contract them with nuclear/leptonic integrals. Retain live native spline
coefficients, reconstructed-W dependence, Wcut and R0 weights in the contraction.

This is a derivation milestone, not an assertion that the factors already
separate completely. Moving transformed limits, physical-W versus reconstructed-W
thresholds, y/x clamps, positivity and the native PDF's interpolation cells
must be accounted for. BY and KNO coupling through the integration remains.
Explore cumulative moments against the native cubic spline basis to handle
joining factors; test exact interval formulas before numerical compression.
Preserve the 300-knot joining prescription and original PDF interpolator.

The first deliverable is a one-point DIS value and 36-column Jacobian agreeing
with the direct fold while doing far fewer expensive PDF/kernel evaluations.
Then extend to three points, the full dataset and controlled parameter excursions.

## 5. Allocate numerical work by value AND derivative error

Replace uniform panel orders with a deterministic refinement policy that
resolves hard boundaries exactly and spends extra nodes where values or
derivatives need them. Smooth regions can use higher-order rules and fewer
panels. Check gradient columns as well as the scalar objective: cancellation
in the total must not conceal component errors. Do not replace the native
histogram by a smooth density; any reduced rule must integrate its actual
piecewise measure, including the atom.

Start against the existing 0.02-error-unit component/gradient refinement gate.
Numerical primitive and quadrature errors share one budget; each approximation
cannot independently spend the entire budget. Tighten the budget as descent
approaches stationarity so a numerically small error cannot dominate a small
true loss gradient. Validate directional derivatives and predicted loss changes
over feasible trust-region directions, not only marginal per-point differences.

## 6. Accelerator and custom-kernel experiments

Once batches remain on device, benchmark a single FP64 NVIDIA GPU using the
same data, kernels, constraints and accuracy. Linux NVIDIA GPU execution is a
supported JAX route; Apple GPU support is still listed as experimental in the
[platform matrix](https://docs.jax.dev/en/latest/installation.html). Verify the
actual hardware/runtime before launching that experiment. A machine change by
itself is not a measured speedup, and the present NumPy synchronization loop
must be removed before assessing accelerator throughput.

If compiled profiles still show poor kernels, implement only the dominant
operation in C++ SIMD or CUDA, with its derivative and batching rules, through
the [JAX FFI](https://docs.jax.dev/en/latest/401/ffi.html). Compare to pure JAX
before accepting the maintenance burden; retain the pinned JAX environment.
Mixed precision is a separate controlled experiment: retain FP64 for moving
boundaries, native validity checks and sensitive reductions, and lower precision
only where values and derivatives still pass the common error budget.

## Execution order and acceptance

1. Implement fused geometry VJPs and angular coefficient contraction; run the
   same ten-step experiment to isolate these low-disruption changes.
2. Build the RES cumulative-integral pilot, including memory/preparation costs;
   expand it only after value, boundary and all-parameter derivative checks.
3. Develop the DIS reordering and error-controlled rules against the direct fold.
4. Benchmark GPU/custom kernels once the work is sufficiently batched. Reprofile
   after every structural change; speedup estimates must not be multiplied.
5. Separately test a constrained least-squares/trust-region optimizer, measuring
   time to the same validated objective/stationarity criterion. Keep the existing
   optimizer for implementation comparisons and retain all 36 free inputs.

Every accepted implementation must pass the full 250-point comparison, all
36 finite-difference columns at multiple feasible vectors, directional checks,
moving-Wcut/width/branch challenges, nonnominal R0 cases, native KNO checks and
independent RES/DIS scanner comparisons. Preserve exact nonsmooth semantics;
use one-sided checks where appropriate. Report fresh loss/gradient latency,
accepted-step latency, compilation, preparation, validation, memory, storage
and total time to a common fitting target separately. Plots retain chi2/dof.

This document preserves the original plan and its baseline profile. Measured
implementation results and limitations are recorded in the linked continuation;
the profile fractions above describe the old implementation.
