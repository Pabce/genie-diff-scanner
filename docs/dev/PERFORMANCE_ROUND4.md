# Fused DIS: further local performance gains

The selected fully differentiated DIS integration reduces the median fresh
250-point value/all-36-column evaluation from **4.871 to 3.097 seconds** on the
local Apple M5 Pro: **36.4% less time, 1.57x throughput**, with six CPU workers in
both cases. A matched ten-step Gauss-Newton continuation takes **31.995 seconds
instead of 52.951 seconds**, a **39.6% reduction**. The previous implementation
is preserved at commit `15482b4`.

These are local four-spectrum timings with float64 and all 36 reviewed XML
controls live. The optimizer, data/errors and native GENIE compatibility policy
are unchanged, including Wcut <= 2.335267203 GeV. Three amplitudes are still
fitted by exact profiling; all 36 physical Jacobian columns remain available.
No GENIE or scanner source/library was changed.

## What changes the cost

The new [x-outer DIS implementation](DIS_X_FUSED.md) calculates GRV/BY structure
functions once per Bjorken-x node and reuses them across native momentum panels.
A single compiled reverse pass per point/species replaces the earlier staged
x-outer Jacobian and Python chunk loop. The log-momentum coordinate cancels the
leading 1/p variation within each native bin, permitting a validated one-node
inner rule. Physical support, native bin edges, spline coefficients/knots,
probabilities, the zero-momentum atom and all numerical geometry remain live.

Combined active RES/DIS quadrature-node counts fall from 51,572,084 to 45,990,833
at the timing vector. The speed gain exceeds this 10.8% reduction because
expensive structure functions are no longer recomputed at each momentum node.
The retained p-outer scalar/batched paths also prune only intervals proven to
lie below physical DIS support; a full-grid survey found 15.9% such DIS panels.
That pruning does not approximate small nonzero contributions.

The selected quadrature is **six x nodes, one logarithmic momentum node, six
phi nodes**, outer join/histogram hint strides **8/8**, normalization order 256.
All 300 native spline knots remain in the physics and inner partition. RES
keeps the existing direct W-outer (p,W,phi)=(3,16,6) rule. Independent refinement
uses p-outer RES (4,40,8), DIS (4,4,8), stride 1; the stronger final check uses
DIS (4,8,8). This is a new numerical representation, not roundoff equivalence
at identical quadrature. Generic defaults remain unchanged; selection is explicit.

## Measured comparison

The benchmark uses the same fixed saved physical vector, chi2=527.500368,
conditional local chi2/dof=527.500368/221=2.386879. Every repetition computes
all 250 points anew, including topology, tensors, host orchestration and
checkpoint I/O. Compilation and warm-up are separate. Benchmark and fit timing
blocks ran sequentially without another test/validation job competing for CPU.

| Metric | Previous direct DIS | Fused x-outer DIS |
|---|---:|---:|
| Fresh full prediction + Jacobian, median of three | 4.871 s | **3.097 s** |
| Individual fresh repetitions | 4.791, 4.871, 4.924 s | 3.049, 3.097, 4.279 s |
| Median nonlinear Gauss-Newton step | 5.272 s | **3.205 s** |
| Ten recorded steps, including rejected trials | 52.951 s | **31.995 s** |
| Full command, including setup and refinement | 158.458 s | **126.844 s** |
| Final chi2 | 527.500368149 | 527.499602922 |

The complete fit command improves by 20.0%; warm descent is not a claim about
cold compilation. The higher third candidate repetition is retained explicitly.
Both fits start from the same previous long-fit endpoint and reset their trust
controllers. Ten recorded steps include the amplitude-only first update. They
make the same accepted-step decisions; their maximum chi2 history difference is
0.000765 and maximum scaled-coordinate difference is 0.004814. The small extra
chi2 reduction is numerical, not evidence of a superior physical optimum.
Neither ten-step continuation establishes convergence.

## Qualification and rejected experiments

At initial/step-5/final checkpoints, all-250 component/column refinement remains
below the original **0.02 experimental random-error-unit** threshold and the
whole-loss-gradient difference remains below the original **5%** threshold.
The initial maximum column difference is 0.00801 units, and the final stronger
independent check gives 0.00800 units and **0.404%** whole-gradient difference.
The stronger final prediction has chi2=527.499980157, only **0.000377** above the
selected coarse value. Final conditional local chi2/dof is
**527.499603/221=2.386876**. Dof uses the local whitened-Jacobian allocation and
is conditional on the fixed active constraints; it is not a covariance claim.

Cheaper rules were rejected after the full 250-point check found failures missed
by an eight-point pilot. The optional continuous volume-plus-Wcut-flux derivative
also remains experimental. Its four-node log-momentum rule agrees with the
independent fine gradient to 0.00101 units and 0.107% in the whole gradient, but
four columns fail self finite differences against its own coarse quadrature
(maximum 0.01949 units, original limit 0.002). Production therefore uses full
**discrete AD**, not that detached numerical geometry. Failed receipts remain
in the audit; thresholds were not changed to select a faster rule.

The selected path passes all 36 feasible self finite-difference columns at both
endpoints (three points; maximum 0.000478 units), plus the original raw-direction
check (4.16e-9 units). Three full-data profiled-residual directions pass within
1.01e-5 units; direct/profiled full-Jacobian recombination agrees within
1.07e-14 units. The stronger full-data refinement is separate from these
derivative checks. All 4,956 native KNO evaluations at steps 0/5/10 pass within
7.78e-16; the two observed multiplicity-cap prescriptions agree exactly on
4,986 samples. Separate scanner checks at three endpoint kinematics have
maximum RES/DIS differences of 0.00539%/0.00312%. These remain sampled inclusive
checks, not a repair of GENIE's uninitialized flag. Detailed receipts and the
complete test-suite result are in the
[audit](../../audit/performance-round4-2026-10-31/README.md). All five saved-data
PDFs were rendered and inspected with chi2/dof diagnostics.

All **247 tests pass**. New regressions cover staged/fused all-column agreement,
physical-zero pruning, logarithmic-coordinate value/derivative consistency,
snapshot validation and the optional nonzero Wcut surface term.

## Reproduction

```sh
JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/new-fused-dis-trial --steps 10 --workers 6 \
  --start-parameters audit/performance-round4-2026-10-31/start-parameters.json \
  --optimizer adaptive-gauss-newton --profile-normalizations \
  --res-w-rules audit/performance-round4-2026-10-31/res-w-rules.json \
  --dis-x-rules audit/performance-round4-2026-10-31/dis-x-production.json \
  --quadrature-rules audit/performance-round4-2026-10-31/quadrature-rules.json \
  --join-strides 2 1 --batch-size 1 \
  --compilation-cache out/shared-jax-cache
```

The [audit](../../audit/performance-round4-2026-10-31/README.md) contains source/
asset identities, source-locked commands, progress logs, resumption receipts,
selected and rejected rules, and saved-data plots. Benchmark
`--dis-x-rules` overrides are recorded explicitly in the identity. Other tunes,
targets, datasets or distant parameter regions require their own refinement,
gradient and native checks; the current recommendation is specific to this
measured local workload.
