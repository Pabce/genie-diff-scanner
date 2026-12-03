# Live 36-control fit optimization

This optimization preserves the 36-control specification, 250 Sealock C12
points, diagonal random errors, initial parameters, projected L-BFGS settings
and native GENIE compatibility constraints of [ALL_XML_FIT.md](ALL_XML_FIT.md).
The independent GENIE/scanner implementations are unchanged.

## Changes

- Compile the nuclear histogram calculation once instead of rebuilding eager
  control-flow computations during every component/species topology selection.
- Compute resonance normalizations and both native DIS splines once per current
  parameter vector. Retain their exact Jacobians; sum the kernel adjoints and
  contract them with those Jacobians. Snapshots reject a different parameter
  vector or a missing derivative payload. This shares work within an evaluation
  and does not freeze fitted dependencies.
- Use component-specific momentum partitions as well as W partitions. RES does
  not need BY/PDF or DIS spline subdivisions. Cached DIS retains its physical
  pion floor, reconstructed-W cuts, PDF interpolation crossings and nuclear
  histogram boundaries.
- Subsample the DIS **integration partitions**, with extra knots near native
  multiplicity transitions and Wcut. The underlying 300-knot native spline,
  values, interpolation and derivatives are unchanged. Coarse/fine partition
  strides are 8/4; `--join-strides 1 1` retains every spline subdivision.
  RES orders remain 20/28; DIS orders 2/4; momentum 2/3 and azimuth 4/6.
  Refinement remains mandatory, rather than assuming this partition reduction
  is sufficient everywhere in the allowed parameter domain.
- Pad W panels to kernel chunk boundaries instead of the next power of two.
- Evaluate value and gradient together during line search and reuse the accepted
  result. This removes the separate accepted-point forward evaluation; rejected
  trials pay for a gradient too. The optimizer and Armijo condition are unchanged.

All moving endpoints, measures, form factors, PDFs and joining factors remain
live. The native KNO arithmetic guard, sharp cuts, branch checks and parameter
bounds are untouched. The production driver uses three point workers.

## Reproduce and validate

Use a fresh directory with the verified preparation assets:

```sh
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/all-xml-optimized-new/fit --steps 10 --workers 3 --validate-only
.venv/bin/python -u scripts/check_all_xml_gradients.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --fit out/all-xml-optimized-new/fit --step 0
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/all-xml-optimized-new/fit --steps 10 --workers 3
```

The validation-only invocation writes the initial history checkpoint. The
subsequent invocation retains it and starts the descent at step one. Repeat
finite differences at step 10, and run the native KNO and component checks.
`check_all_xml_optimization.py` additionally compares all 250 values and all
36 derivative columns with saved old point evaluations at the exact old
initial and endpoint vectors. It requires the working baseline point caches;
those caches are not used to predict a new fit point.

`evaluation-timings.jsonl` identifies the parameter hash, level, derivative
request, elapsed time, computed versus cached points and active node count.
Only fresh evaluations measure physics throughput. Accepted-step times exclude
initialization, periodic refinement, plotting and native qualification. Cold
compilation and validation remain separate costs from steady-state descent.

## Completed comparison

The [audit](../../audit/all-xml-optimized-2026-10-30/README.md) records the fresh
ten-step rerun on an Apple M5 Pro, CPU float64:

| Measurement | Previous live path | Optimized live path |
|---|---:|---:|
| Median step, steps 2-10, three workers | 70.89 s | 11.03 s |
| Recorded work over ten accepted steps | 950.74 s | 139.36 s |
| Final chi2/N | 4.075780 | 4.075608 |
| Final chi2/nu, nu=216 | 4.717338 | 4.717139 |

The comparable median improves **6.43x**. The total includes an additional
execution difference: the old first step used one worker, while the new first
step used three. Both first steps took three line-search trials; later steps
accepted the first trial. Each accepted optimized gradient computed all 250
physics points freshly, as recorded in the timing receipts.

All 119 tests pass. All-column finite differences pass initially and finally;
dataset-wide refinement passes at steps 0/5/10. Native KNO checks pass at those
three checkpoints and endpoint scanner comparisons pass separately for RES
and DIS. The old/new trajectories visually overlap. This remains a ten-step
functionality experiment with diagonal random errors and no priors; neither
convergence nor useful constraints on every parameter have been established.
