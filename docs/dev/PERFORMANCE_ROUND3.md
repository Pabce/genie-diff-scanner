# Exact DIS evaluation optimizations

The late-fit 250-point value and all-36-column calculation falls from **6.753 s
to 5.054 s** on the local CPU, a **25.2% reduction** (1.34x throughput).
Holding three workers fixed gives **5.611 s**, a **16.9% reduction** from code
changes alone. Six workers improve this workload; eight offered no useful gain
in the initial worker sweep. These are medians of three fresh full evaluations,
including topology, tensors, host work and per-point checkpoints. Compilation
and warm-up are recorded separately. Every timed call computed all 250 rows.

The benchmark vector is the previous accepted long-fit endpoint,
chi2=528.837054, conditional local chi2/dof=528.837054/220=2.403805. It uses the
same stronger late-fit rules, rather than comparing with the cheaper rules used
early in the project. The four spectra, released random errors, float64,
36 XML controls, native compatibility constraints and optimizer are unchanged.
GENIE and scanner sources/libraries are unchanged.

## Changes and measured contributions

The sampled serial profile attributes about 88% of RES/DIS evaluation time to
DIS. The full tensor Jacobian costs about 1 ms; shared preparation about
2.5 ms. Optimizing those inexpensive stages would not address the main cost.

| Implementation | Workers | Median full AD evaluation |
|---|---:|---:|
| Previous implementation, e022a67 | 3 | 6.753 s |
| Shared nuclear measure and polynomial join | 3 | 6.540 s |
| Also reconstruct only selected W endpoints in AD | 3 | 6.112 s |
| Also prepare exact native PDF triangle planes | 3 | 5.611 s |
| Final implementation | 6 | 5.054 s |

These incremental measurements are sequential benchmark blocks, not an additive
breakdown of kernel costs. Their individual repetitions and warm-up costs are
retained in the audit. The native-join ablation with shared nuclear probabilities
alone took 6.765 s: no standalone speed claim is made for that change.

1. **Native join coefficients.** Construct the same 300-knot native spline, then
   express each interval as a cubic in its local coordinate. Horner evaluation
   reduces repeated arithmetic. A constant-time locator uses the uniform-grid
   contract and corrects against the actual stored neighboring knots. Native
   right-side ties, zero-neighbor linear intervals and support/clipping remain.
   Coefficients and knot positions are rebuilt and differentiated at every
   parameter vector; Wcut and all KNO controls remain live.
2. **Selected boundary identities.** The current-point topology pass already
   sorts the full W boundary array. It now retains the original identities of
   each interval's endpoints. The AD calculation reconstructs those endpoints
   directly instead of sorting and differentiating a large mostly clipped mesh.
   It retains the same stable permutation, clipping/tie derivatives, moving
   momentum boundaries and quadrature nodes. Topology is never reused across
   different parameter vectors. The original sorted geometry remains available
   as an independent test path, and batched execution uses the same contract.
3. **Native PDF planes.** Each fixed GRV triangle is exactly affine in its two
   local log coordinates. Precompute its three coefficient vectors from the
   native vertices, select the same triangle, and evaluate one plane. This
   replaces four corner gathers and evaluation of all candidate triangles.
   The x/Q2 clamps, diagonal tie choices, flavour reconstruction and live
   PDF-floor derivative remain unchanged. This differs from the earlier
   current-Q2 slice experiment, which was not faster. The preparation itself is
   pure JAX algebra and also has a vertex-derivative regression test.
4. **Shared nuclear probabilities.** Current histogram weights and the p=0
   atom travel with the shared parameter snapshot. Their exact Jacobians enter
   the final chain rule, rather than recomputing them in every sparse kernel.
   A nontrivial nuclear-tail test checks the R0 derivative explicitly.

No response approximation, altered quadrature, smooth cut, detached live cache,
reduced precision or fixed fit control is introduced. Both original spline/PDF
evaluators remain available as references.

## Qualification and matched optimizer trial

At the fixed late-fit vector, all 250 component values and 36 derivative columns
agree with the preserved implementation to at most 8.26e-15 and 1.89e-14 random
error units respectively (derivatives per scaled fit coordinate). The relative whole-objective gradient difference is
1.36e-13. These are equivalence checks at identical quadrature, separate from
quadrature convergence. The existing 0.02 component/column and 5% objective-
gradient refinement gates remain unchanged, as does Wcut <= 2.335267203 GeV.

Matched baseline/optimized continuations start from the identical saved physical
vector and reset both trust controllers. Both retain exact profiling of three
amplitudes, 33 nonlinear coordinates and the full 36-column physical Jacobian.
Ten recorded steps comprise one amplitude update and nine nonlinear updates.
Initial, every-five-step and final refinement are separate from recorded descent
work. No convergence claim follows from this performance trial.

| Matched continuation | Previous code, 3 workers | Optimized code, 6 workers |
|---|---:|---:|
| Descent work, ten recorded steps | 72.636 s | **52.007 s** |
| Median nonlinear step | 7.224 s | **5.259 s** |
| Complete fit command, including setup/checks | 202.089 s | **172.672 s** |
| Final chi2 | 527.500368149 | 527.500368149 |

Descent work decreases **28.4%**; the complete command decreases **14.6%**.
Both controllers make the same acceptance/rejection decisions. Across all saved
steps the largest chi2 difference is 2.22e-13, and the largest scaled-parameter
difference is 1.11e-14. The final conditional local diagnostic is
chi2/dof=527.500368/221=2.386879, accounting for the newly active proton
two-hadron-weight bound as well as the pre-existing constraints. Timings of
initial compilation and separate checks must not be described as warm steps.

Detailed final fit and independent validation receipts are in the
[audit](../../audit/performance-round3-2026-10-31/README.md).

All **241 tests pass**. Independent stronger full-data endpoint quadrature
differs by at most 4.65e-5 component and 5.99e-4 derivative error units; the
whole-gradient relative difference is 0.2457%. All 36 feasible finite-difference
columns pass at both endpoints (three sampled points, maximum 1.20e-9 units).
Three raw directions pass within 2.02e-9 units, and three full-data profiled
residual directions within 5.88e-6. Direct/profiled full-Jacobian recombination
agrees within 7.13e-15 units.

All 4,956 native KNO evaluations at steps 0/5/10 pass, with maximum suppression
difference 6.66e-16. The two observed native multiplicity-cap prescriptions agree
exactly at 4,986 sampled points inside the compatibility contract. Separate
scanner checks at three endpoint kinematics have maximum RES/DIS discrepancies
0.00521%/0.00318%. These remain sampled inclusive checks, not a repair of the
native uninitialized flag. Both comparison PDFs were rendered and inspected;
every panel retains the numerator and effective denominator of chi2/dof.

## Reproduction

The numerical configuration is direct W-outer RES (p,W,phi)=(3,16,6), scalar
DIS (3,4,6) with native join stride 2, and normalization order 256. The reference
is independent p-outer RES (4,40,8), DIS (4,4,8), stride 1. The additional
stronger endpoint check uses DIS (4,8,8), stride 1. The generic numerical and
worker-count defaults remain unchanged; six workers are a measured choice for
this local workload, not a universal setting.

```sh
JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/new-performance-trial --steps 10 --workers 6 \
  --start-parameters audit/performance-round3-2026-10-31/start-parameters.json \
  --optimizer adaptive-gauss-newton --profile-normalizations \
  --res-w-rules audit/performance-round3-2026-10-31/res-w-rules.json \
  --quadrature-rules audit/performance-round3-2026-10-31/quadrature-rules.json \
  --join-strides 2 1 --batch-size 1 \
  --compilation-cache out/shared-jax-cache
```

`scripts/benchmark_current_fit.py` measures fresh full AD evaluations at a saved
fit's final vector. `--code-root` selects an archived implementation and
`--reference` compares saved values and all columns at exactly that vector.
Every call has a separate output directory; verified completed repetitions may
resume, but a partial timing is never mistaken for fresh full work. Source,
asset, fit, runtime and command identities accompany the results.
