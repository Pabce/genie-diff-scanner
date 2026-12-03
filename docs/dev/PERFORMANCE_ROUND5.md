# Direct x-coordinate contraction: another local optimization pass

At identical quadrature, the fresh full-250 prediction/all-36-column evaluation
falls from **2.885 to 2.399 seconds**, a **16.8% reduction** (1.20x throughput).
The matched ten-step Gauss-Newton continuation takes **27.051 instead of
33.197 seconds**, **18.5% less descent time**. Both runs use six CPU workers,
float64, all 36 reviewed XML controls and the same GENIE compatibility constraints.
The preserved baseline is commit `a8ccb57`.

This pass changes algebra before ordinary AD, not the integration rule. Values
and every derivative column agree with the baseline to roundoff. The same
accepted/rejected trust-region decisions lead to chi2=526.247361790 in both
continuations. GENIE and scanner sources/libraries are unchanged.

## Changes and measured choices

A synchronized eight-point profile puts about 84% of RES/DIS time in DIS, with
72% of DIS time in its compiled derivative kernel. The selected
[direct x-coordinate contraction](DIS_X_CONTRACTION.md):

1. Cancels the W/x Jacobian factors before differentiation and evaluates nu and
   angular geometry directly from x, avoiding repeated reconstruction through W.
2. Moves the live x-dependent nuclear modification outside the momentum loop,
   applying it once per outer x node alongside the structure functions.
3. Contracts the positive angular polynomial directly instead of forming three
   separate energy-moment arrays. It keeps finite electron mass, the original
   angle nodes/lower limit and the native half derivative at zero clipping.
4. Cancels the p factor in the logarithmic dp/p measure exactly. All endpoint,
   spline, histogram probability and zero-momentum-atom derivatives remain live.

Topology indices use int32; all floating-point physics stays float64. No custom
physics derivative, frozen parameter-dependent cache, new response table or
looser numerical tolerance is introduced. The original W-coordinate angular
contraction remains available as an independent reference.

Endpoint sharing was also tested. A linear encoding of adjacent repeated roots
avoids the first prototype's host sort, but the full comparison still shows no
measured benefit: 2.420 s for shared-endpoint x contraction versus 2.371 s without
it in the ablation block. Shared endpoints with the old W contraction take
3.097 s. This tested option remains **off by default**. The separately repeated
standard evaluator result, 2.399 s, is used for the final speed claim.

## Paired benchmark and optimizer trial

The timing vector is the previous accepted endpoint, chi2=527.499603 with
conditional local dof 221. Each timed call recomputes all 250 rows and includes
host topology, tensors, all 36 derivative columns and checkpoint I/O. Compilation
and warm-up are separate. Timing blocks ran sequentially without another test
or validation job competing for CPU. These are local Apple M5 Pro timings.

| Metric | Previous x-outer DIS | Direct x contraction |
|---|---:|---:|
| Full value + Jacobian, median of three | 2.885 s | **2.399 s** |
| Individual fresh repetitions | 2.817, 2.885, 2.940 s | 2.364, 2.408, 2.399 s |
| Median nonlinear Gauss-Newton step | 3.361 s | **2.660 s** |
| Ten recorded steps including rejected trials | 33.197 s | **27.051 s** |
| Complete command with setup and refinement | 128.183 s | **121.527 s** |
| Final chi2 | 526.247361790107 | 526.247361790107 |

The complete short command improves by **5.2%**: independent refinement and
setup are now most of its cost. Warm descent savings must not be presented as
cold-start savings. Both fits start from the same latest physical vector and
reset the controller; the three amplitudes are fitted by exact profiling and
the other 33 coordinates by the unchanged Gauss-Newton method. The first
recorded step re-solves amplitudes. All 11 nonlinear trial decisions match,
including two rejected trials. Across the saved histories, the maximum chi2
difference is 3.34e-13 and the maximum scaled-coordinate difference is 4.22e-14.
Neither continuation establishes convergence.

## Numerical and native validation

At the timing vector, maximum component and scaled-coordinate derivative
changes are **1.62e-14** and **2.21e-14 experimental-error units** respectively;
the whole-loss-gradient relative change is 5.43e-14. This identical-rule check
is separate from independent convergence checks.

Full-data initial, step-5 and final refinement pass the original 0.02 component/
column and 5% whole-gradient gates. Stronger independent p-outer endpoint
quadrature gives maximum value/column differences 4.97e-5/0.008252 error units,
and **0.371%** whole-gradient relative difference. Its chi2 is 526.247747511,
only **0.000386** above the selected value. The selected diagnostic is
**chi2/dof=526.247362/221=2.381210**, with local linear dof conditional on the
fixed active constraints and allocated across shared parameters.

All 36 feasible self-FD columns pass at both endpoints at three sampled points
(maximum 0.000482 units, unchanged 0.002 gate). Three raw directions pass within
2.19e-9 units, and three full-data profiled-residual directions within 1.11e-5.
Direct/profiled Jacobian recombination agrees within 9.81e-15 units.
All 4,956 native KNO samples at steps 0/5/10 pass within 7.22e-16; both observed
native cap prescriptions agree exactly on 4,986 samples. Three sampled scanner
endpoint checks have maximum RES/DIS differences **0.00960%/0.00307%**. These are
inclusive checks, not a repair of GENIE's uninitialized flag. The original
Wcut <= 2.335267203 GeV compatibility ceiling is intact.

Unit regressions cover all-column staged/fused agreement at different cuts/R0,
shared/unshared endpoint chains, and finite-mass x/W node values and derivatives
including negative-response positivity clipping. All **253 tests pass**. Complete test output and all
validation receipts are in the [audit](../../audit/performance-round5-2026-10-31/README.md).
Five saved-data PDF plots were rendered and inspected, retaining chi2/dof boxes.
Nominal plot values also agree with the preserved baseline within 7.13e-15
error units. Both timed implementations evaluate the same 45,991,107 active
RES/DIS quadrature nodes; the gain comes from reduced work per node.

## Reproduction

The numerical settings are unchanged from round four: x-outer DIS with six x
nodes, one logarithmic momentum node, six phi nodes, outer join/histogram hint
strides 8/8 and normalization order 256; W-outer RES (3,16,6). Independent
p-outer refinement uses RES (4,40,8), DIS (4,4,8), stride 1, with DIS (4,8,8)
for the additional stronger endpoint check.

```sh
JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/new-contraction-trial --steps 10 --workers 6 \
  --start-parameters audit/performance-round5-2026-10-31/start-parameters.json \
  --optimizer adaptive-gauss-newton --profile-normalizations \
  --res-w-rules audit/performance-round5-2026-10-31/res-w-rules.json \
  --dis-x-rules audit/performance-round5-2026-10-31/dis-x-production.json \
  --quadrature-rules audit/performance-round5-2026-10-31/quadrature-rules.json \
  --join-strides 2 1 --batch-size 1 \
  --compilation-cache out/shared-jax-cache
```

The existing fused path selects the direct x contraction by default; no new fit
flag or physics parameter is needed. Scalar/p-outer and staged references remain.
The [audit](../../audit/performance-round5-2026-10-31/README.md) contains the preserved
baseline identity, ablation source patch, commands, checkpoints and selected/
unselected timing results. Broader datasets, targets and tunes still require
their own numerical and native qualification.
