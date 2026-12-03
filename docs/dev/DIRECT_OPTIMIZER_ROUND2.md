# Direct calculation and adaptive optimizer continuation

This experiment keeps the same four spectra (250 points), 36 selected XML
controls, float64 local CPU evaluation, random-error objective and native GENIE
constraints. It does not change GENIE or the scanner. The five investigations
are implemented independently so an accurate but slower experiment need not
become the default.

## Adaptive fitting

`--optimizer adaptive-gauss-newton` uses the actual/predicted objective reduction
to accept trials and adjust radius/damping. Predictions use the displacement
**after** native and smooth-branch projection. The identity metric is the default;
`--trust-metric sensitivity` offers conservative RMS sensitivity scaling with a
floor of one, so flat directions are never amplified. The old fixed-radius
`gauss-newton` and `lbfgs` choices remain reproducible comparisons.

`--profile-normalizations` fits the three nonnegative QE/MEC/RES amplitudes
exactly at every outer point, leaving 33 nonlinear coordinates. All 36 parameters
remain fitted. Full component Jacobians and final local degrees of freedom
include the three amplitudes. The nominal prediction is history step zero;
the first normalization-only improvement is a separately timed step one.
The unit-scale calculation has its own truthful physics-cache key. Recombined
predictions, fitted coordinates and active-set status have separate receipts.

The exact profile Jacobian includes the residual-dependent coefficient term.
Rank deficiency or an active-set transition returns an explicit missing profile
Jacobian and selects a full 36-coordinate constrained GN fallback. That fallback
uses the ordinary full model without silently profiling another displacement.
Zero amplitudes use the existing inward-representable bound convention; the
native guard is unchanged. See [derivation and tests](PROFILED_OPTIMIZER.md).

Every accepted step is checkpointed. Rejected trials record the actual step,
rho, timing and serializable controller state; an interrupted trial can resume
without resetting its radius. Native feasibility is checked before acceptance.
The existing independent full-data component/all-column refinement gate runs
initially, every five steps and finally, including the relative loss-gradient
check. A short fit is still a functionality experiment, not a convergence claim.

## Direct integration experiments

`--res-w-rules` selects optional direct W-outer RES quadrature per numerical
level. Nuclear moments are integrated within native momentum bins and contracted
with hadronic factors evaluated once per W node. There is no prepared response
table. Live cut/width endpoint fluxes are explicit, including coincident
resonance caps. Independent stronger quadrature and finite differences qualify
this route before a performance comparison; existing p-outer RES remains the
reference and default unless measured evidence warrants promotion.

`--pdf-mode slice` selects an exact current-Q2 native GRV interpolation slice.
It preserves live PDF-floor derivatives, x clamps and native triangle ties.
The [slice and individual-panel experiments](DIS_SLICE_EXPERIMENT.md) show no
useful runtime gain, so native interpolation remains the default. Computing both
panel rules at every vector costs more than the proposed node selection saves.

`--batch-size N` groups direct point/species calculations by current topology
capacity. Geometry and shared derivatives remain live; no topology is reused
across vectors. Scalar per-point pullbacks are vectorized without constructing
cross-point Jacobians. Point caches and specialized qualification receipts keep
their original semantics. The default remains one until uncontended full-fit
timings establish a gain over three scalar workers.

An optional `--compilation-cache PATH` shares JAX executable compilation locally
between comparisons. Set `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0` to
retain the many short compilations too (JAX defaults to a one-second threshold).
The trial launcher records this executable-cache policy separately.
JAX keys compiled executables by computation/runtime;
this is not a cache of cross-section responses. Compilation, validation, cached
replay and fresh physics timings must be reported separately.

## Reproduction

```sh
JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/round2-new --workers 3 --steps 10 \
  --optimizer adaptive-gauss-newton --profile-normalizations \
  --res-w-rules config/res-w-round2.json --batch-size 1 --join-strides 4 2 \
  --compilation-cache out/shared-jax-cache
```

Use fresh versioned output directories. Resume the same directory with identical
settings, or use `--resume-from` with matching source, driver, assets and numerical
identity. Full 36-column and feasible-direction checks, native KNO checks, and
separate scanner RES/DIS endpoint comparisons remain required. Plot panels must
show chi2/dof with the numerator and denominator, accounting for shared fitted
parameters through the full model's local sensitivity rank.

For a longer descent that needs tighter numerical rules, `--start-from RUN`
starts a fresh stage at the saved parameters (`--start-step N` selects an older
checkpoint explicitly). This differs from exact `--resume-from`: it copies no
physics caches or old qualification, rechecks the starting vector, and records
the source identity, history and selected entry. The physical model, data,
coordinate definitions, native constraints and optimizer policy must still
match. Local step numbering restarts at zero; plots combining stages must mark
the numerical-rule change. The trust-region state is retained, and the three
normalizations are solved again under the new numerical rules.

`--quadrature-rules FILE` accepts JSON `coarse` and `fine` pairs of RES/DIS
`[momentum, W, phi, normalization]` orders. Use it with `--join-strides` and
`--res-w-rules` to tighten accuracy without changing the physical model. Neither
restart option relaxes the 0.02-error-unit component/column gate or the 5%
objective-gradient gate. A failed check remains a failed artifact.

`--start-parameters FILE` accepts a JSON object with `parameters` naming every
fitted control in physical units and optional `provenance`. This is an explicit
starting-point input for a changed model or compatibility domain: it imports
no old caches, derivatives, qualification or optimizer state. The current
constraints and initial refinement must pass. It is distinct from an exact
resume and from the source-matched numerical restart above.

The later [long fit](LONG_GAUSS_NEWTON.md) adds a Wcut restriction for an
uninitialized native legacy-multiplicity flag. The ten-step benchmark here
lies below that limit and its recorded result is unchanged.

## Measured selection and qualification

The selected fit command above uses W-outer RES, scalar native-PDF DIS,
profiled adaptive GN, join-panel strides 4/2 and the unchanged 0.02-error-unit
component/derivative gate. All 36 controls remain fitted. Dataset, physical
constraints and released-random-error objective are unchanged.

| Ten-step run | Final chi2/N | Descent work |
|---|---:|---:|
| Original direct, fixed-radius GN | 2.761804 | 63.30 s |
| W-outer RES, fixed-radius GN, original rules | 2.761951 | 43.70 s |
| W-outer RES, adaptive GN alone, original rules | 2.865980 | 38.56 s |
| Profiled adaptive GN, tighter DIS rules | **2.656208** | **41.35 s** |

The selected run reaches chi2/N<=2.8 in 18.43 s (step 6), versus 58.50 s
(step 9) originally: 3.17x less descent time to the common target. Its complete
fit command took 131.72 s including setup, initial and periodic numerical checks;
independent post-fit gradient/native validation is additional. Step one of the
profiled history is explicitly the exact amplitude solve. No run claims
convergence. Final chi2/dof is 664.052/215 = 3.088614, using the full-model local
sensitivity rank and all fitted amplitudes.

The final paired benchmark holds the endpoint and tighter numerical rules
fixed, runs three workers and recomputes every one of the 250 values/all-36
Jacobians on every call. Three interleaved repetition medians are 5.0083 s for
original direct, 3.4794 s for W-outer RES plus scalar DIS (1.44x), and 3.3396 s
with batched DIS (1.50x). These include tensors, shared quantities, topology,
host work and checkpoint I/O. Compilation is excluded from this warm benchmark.
Batching adds only 4.2% to the selected full workload, so scalar DIS remains the
recommendation. The first batched fixed-GN trial took 79.09 s of descent work
because new topology shapes required compilation; that result is retained.

The first profiled trial reached 2.615075 in 31.37 s but is **not promoted**.
A stronger reference exposed a 0.0216847-error-unit PDF-floor derivative error
at step 5/point 221, exceeding the existing 0.02 gate despite the original
coarse/fine pair differing by only 0.0199611. The fit was rerun from nominal
with strides 4/2; no gate was relaxed and no failed checkpoint was relabeled.
For the replacement, three sensitive DIS checks compare with orders 5/12/10
and every native join interval: maximum derivative difference is 0.0162204,
fine-rule difference 0.0002688. Two stronger reference orders agree within
1.08e-10 derivative error units at these points. This is a bounded independent
check, not a full-spectrum highest-order calculation or a rigorous error bound.

All 226 tests pass. Full-data value/all-column refinement passes at steps
0/5/10, including the loss-gradient check. Raw all-36 finite differences and
three feasible directions pass initially and finally; the largest FD error is
4.49e-7 error units. Full-data profile residual directions pass with worst
error 2.35e-7, and all-36 direct recombination agrees within 1.92e-14. Native
KNO passes 4,956 case evaluations across three checkpoints. Independent scanner
RES/DIS endpoint differences are at most 0.00853%/0.00773% at the three check
points. GENIE/scanner are unchanged. Five final PDF renders were inspected,
including chi2/dof boxes. The [audit](../../audit/direct-optimizer-2026-10-30/README.md)
preserves the superseded run, failures, corrected fixtures, commands, runtime
identities, timings and final figures.
