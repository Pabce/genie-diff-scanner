# Retained-removal nuclear CCQE expectation

`models/nuclear_qel_high_energy.py` provides an isolated expectation
for the LocalFGM removal-energy draw retained by the native zero-momentum
branch. The spatial momentum used by the cross section is exactly zero. The
latent sampled magnitude remains only in the correlated removal energy
`Er(p_draw)=sqrt(mi²+kFi(0)²)+offset-sqrt(mi²+p_draw²)`.

The [source contract](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/high-energy-source-plan-v1/contract.md)
records the native sampling order and strict energy-cutoff branch. Native
`Integral` makes one draw in this branch. This deterministic expectation is a
different observable from the random result of one native call; validation
uses independent native state quadrature and the exported latent measure.
The module does not select the branch, implement the cutoff switch, or claim
a complete tune total. It does not consume a vertex R0 or direction measure.

The explicit `RemovalSpec` accepts the finite native histogram count cell and
the two supported removal switches. It has no MB replacement or SF1d sampling
profile. Conditional positive-removal normalization is evaluated at radius
zero and remains live. Invalid generated-state measures invalidate the result,
even when the binding mode makes removal inactive. Constant removal reduces
to one stationary angular integral after this measure check; the histogram
parameters are then mathematically inactive in the cross section.

The correlated rule integrates the [stationary provider](NUCLEAR_QEL_STATIONARY_PORT.md)
against Gaussian quadrature for the exact native histogram measure. Invalid
states contribute an unresolved probability and invalidate the total; they are
not conditioned away. Species count is already in the stationary kernel.
Raw numerical errors are NaN, successful gradients remain unqualified, and
explicit undefined child derivatives are retained.

The four focused measure/status tests passed in 2.37 seconds. The current
histogram dependency requires a nonnegative configured removal offset;
negative sampled removal remains represented when momentum dependence is on
and force-positive is off. MB replacement is explicitly excluded.

The [hardened value pilot](../../audit/full-port-execution-2026-10-31/nuclear-qel-high-energy/pilot-v2/summary.json)
checks C12 νµ and anti-νµ at E=12 GeV, with constant or momentum-dependent
positive removal, pmax=1.0005, cutoff=0.70037, SRC=0.2 and offset=0.0317.
The independently linked native observer integrates its native TH1 measure
with Gaussian rules and the sealed stationary native angular density. Its
latent momentum appears only in removal energy; all physical states have
zero spatial momentum. Three pure rules (p8/q32, p16/q64, p32/q128) and two
native rules (p8/q64/phi16, p16/q128/phi32) agree to maximum relative differences
1.264e-14 (native versus pure) and 8.083e-15 (last pure refinement). These are
four bounded value checks; raw runtime errors remain NaN and gradients remain
unqualified. The original pilot is preserved, and an assertion/export-only
[source bridge and numerical replay](../../audit/full-port-execution-2026-10-31/nuclear-qel-high-energy/removal-map-guard-v1/replay.json)
proves all eight native numerical outputs unchanged after actual loaded
Z-removal-map provenance was added.

The [native dispatch/state proof](../../audit/full-port-execution-2026-10-31/nuclear-qel-high-energy/dispatch-v2/REPORT.md)
checks cutoff−ULP, equality, cutoff+ULP and AverageOverNucleons=false. Equality
belongs to the ordinary branch; immediately above it the parent model's
momentum is zero while the LocalFGM child retains the latent draw and equal
correlated removal energy. Disabling averaging preserves the held state. The
returned native adaptive rates are explicitly unqualified. A failed initial
fixture reconfiguration is retained: native LocalFGM LoadConfig inserts its
removal-map entries without replacing prior Z values. The corrected fixture
sets explicit controls before factory construction and checks the actual map.

The [per-state comparison](../../audit/full-port-execution-2026-10-31/nuclear-qel-high-energy/point-bridge-v2/summary.json)
checks all 64 native latent states from those four profiles, including the
individual stationary angular values, histogram nodes, weights and correlated
removal. The maximum native angular difference is 3.407e-14 relative; the
largest absolute node/weight difference is 5.524e-15. No new native samples
were needed. The failed original checker used an incorrect field name before
its first saved case; its source and failure are retained separately.

The [independent pure-source review](../../audit/full-port-execution-2026-10-31/review-nuclear-qel-retained-removal/REPORT.md)
found no algebra defect within the stated non-MB profile. The
[actual removal-map provenance closure](../../audit/full-port-execution-2026-10-31/review-nuclear-qel-retained-removal/removal-map-resolution.json)
verified the hardened observer and all eight exported native profiles. The
[composition proof](../../audit/full-port-execution-2026-10-31/nuclear-qel-high-energy/compositional-bridge-v1/PROOF.md)
and its AST check establish that the outer latent measure is independent of
the 42 form-factor coordinates; their dependency has a separate stationary
all-XML seal. The
[integrated derivative campaign](../../audit/full-port-execution-2026-10-31/nuclear-qel-high-energy/qualification-v1/summary.json)
passed for the correlated positive-removal C12 νµ E=12 GeV fixture. It refines
all 42 form-factor derivatives and directly checks two native finite-difference
steps for pmax, cutoff, SRC fraction, removal offset, energy, cross-section
scale, BBA07-Gep-p2, QEL-Ma and AnomMagnMoment-P. The largest scaled native
derivative mismatch is 1.908e-8, and native finite-difference refinement is
3.360e-8. Pure p16/q64 to p32/q128 refinement is 1.105e-14 for all form-factor
derivatives and 3.447e-15 for the five nuclear/energy derivatives. Independent
native rule refinement uses p16/q64/phi16 and p32/q128/phi32; the fine native
value differs from the pure value by 2.084e-14 relative.

The 42-coordinate compositional argument uses the sealed stationary provider,
the verified outer-measure independence and the 64 actual state comparisons;
it does not infer arbitrary-state qualification from those fixtures. Four
representative form-factor coordinates also have direct integrated native
checks. Histogram count/fill/cap coincidences, angular support coincidences,
and the branch-switch cutoff remain outside ordinary derivative acceptance.

The [isolated execution receipt](../../audit/full-port-execution-2026-10-31/nuclear-qel-high-energy/standalone-v1/receipt.json)
checks eager execution, JIT, JVP and VJP for all 47 coordinates in a fresh
Python process with unavailable GENIE/XML/PDG paths and no loaded GENIE or
ROOT libraries. The qualified νµ fixture and an analytic below-threshold ντ
zero case pass in 92.79 seconds; the latter does not expand the native value
or derivative fixture domain. The [seal](../../audit/full-port-execution-2026-10-31/nuclear-qel-high-energy/seal.json)
binds these results to source, runtime, input and review identities.

Raw API gradients remain `UNQUALIFIED` because arbitrary caller-supplied
numerical orders require their own convergence check. The ordinary moving-shell
radial average remains independent, and no complete nuclear-QE or tune total is
claimed.
