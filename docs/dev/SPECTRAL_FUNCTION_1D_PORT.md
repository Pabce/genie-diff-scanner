# SpectralFunc1d public probability and removal profile

The pure JAX kernel in `nuclear_spectral1d.py` reproduces the pinned native
`SpectralFunc1d::Prob` and its momentum-correlated removal spline. A normalized
projection of this public probability is available only through the explicit
`measure_profile='native_public_probability'` argument. It is **not** a claim of
native generated-state equivalence: the native rejection ceiling is invalid for
both tables, and no saturated sampler distribution is promoted as physics.

The native model selects assets by Z=6 or Z=26, even for isotopes other than C12
and Fe56. The loader requires caller-supplied files with exact recorded hashes;
no upstream data payload is bundled. Each momentum/removal file has 40 knots.
The inherited FermiMomentumTable is not read by this probability or generation
path; it can still matter to other consumers of the nuclear model. Microscopic
spectral-table production parameters remain external phase-two dependencies.

## Exact interpolation and controls

`SpectralFunc1d.cxx:165–249` loads the four files, configures the two switches,
cutoff and removal map. `Spline.cxx:363–416` applies a not-a-knot ROOT TSpline3,
returns zero outside the closed knot range, and uses special one-zero-neighbor
ramps. The shared live cubic service supplies the ordinary polynomial pieces.
The native right-zero branch uses the same increasing ramp as the left-zero
branch. Fe56 therefore jumps immediately above p=.77 GeV and at p=.79 GeV.
The port preserves this wrapper behavior, exact-knot interval selection and the
native `Prob` nonnegative clamp; it does not smooth or repair the table wrapper.

`UseRFGMomentumCutoff` selects whether `RFG-MomentumCutOff` truncates the public
probability. Every quadrature panel is split at a knot and clipped to the live
cutoff. The cutoff derivative includes the moving normalization. When the
switch is off the cutoff is inactive, as verified by native overrides.

`UseRFGRemovalE` selects a constant offset or the momentum-dependent removal
spline. The constant follows the native first configured isotope of a given Z,
with the native 1<=Z<140, Z<=A<3Z enumeration and nonnegative clamp. If no key
exists, the source binding-energy formula applies. `resolve` returns the exact
selected key. The offset is inactive when the spline branch is selected.
Discrete switches, isotope selection and asset identity are not differentiable
parameters. Exact cutoff/knot and zero-offset clamp boundaries are rejected by
`derivative_domain`; open cutoff intervals are qualified.

The explicit public-shape rule integrates dp, retains the deterministic removal
correlation and normalizes by its own live integral. It reports six moments
`[1,p,p²,w,pw,p²w]`. Positivity of both pinned wrapper functions is independently
checked at all polynomial extrema and one-sided endpoints. A five-point Gauss
rule on each interval integrates these polynomial observables exactly to
roundoff (maximum degree eight); order eight is an independent refinement check.
Arbitrary observables and externally changed assets do not inherit that claim.
No joint radial/cross-section-fold or full tune closure is implied.

## Native validation and separate sampler disposition

The [qualification receipt](../../audit/full-port-execution-2026-10-31/nuclear-spectral1d/qualification-v3/summary.json)
locks the source, shared cubic, full XML tree, exact data, native binary and
actual loaded images. Fifty native configurations cover both asset families,
all cutoff/removal switches, C13/Fe54 routing, active and inactive controls.
There are 8,400 native points, including every knot and both sides, and 16 native
finite-difference comparisons at two steps across the two active XML controls.
Maximum point error is 8.89e-16; independently integrated normalized moments
agree within 3.34e-16; scaled native derivative error is 5.84e-11. All 16 focused
SF1d and 2D spectral tests pass. Native samples only cross-check the deterministic
removal prescription; they are not used to fit a measure.

`GenerateNucleon` uses the maximum of 100 grid values at 10 MeV spacing as its
rejection ceiling (`SpectralFunc1d.cxx:181–202`). Native public probability
exceeds that ceiling: C12 5.4816304 versus 5.4805079, Fe56 6.3070495 versus
6.305935. The true accepted distribution is saturated in small peak regions.
An independent native adaptive integral records a lost unnormalized mass
fraction of 1.84e-6 / 1.33e-6 without the cutoff, relative to the corresponding
public-shape normalization. This is a sampler defect disposition, separate
from the preserved spline-wrapper discontinuity. The generated-state measure
remains unavailable pending an explicit physics choice; the public-shape
projection is never used as a silent replacement.

Reproduce with the local development linker receipt:

```sh
.venv/bin/python scripts/build_nuclear_spectral1d_reference.py
.venv/bin/python scripts/validate_nuclear_spectral1d.py --output out/sf1d-new
.venv/bin/python scripts/validate_nuclear_spectral1d.py --output out/sf1d-new --resume
.venv/bin/pytest -q tests/test_nuclear_spectral1d.py
```

The oracle uses narrow header access to inspect linked native spline/ceiling
objects, with no source, layout or ABI change. Native independent integrals call
public `Prob`; momentum/removal samples call the real generator. Long work uses
the shared resource lock, per-configuration progress and verified atomic
checkpoints. [Timing](../../audit/full-port-execution-2026-10-31/nuclear-spectral1d/timing-v1.json)
measures the six public-shape moments and two-column Jacobian only.

The final v3 analysis reuses all 50 hash-verified native configurations after
the independent ROOT lookup repair. SF1d does not call that histogram lookup;
its public probability/removal values and derivatives are unchanged. The
validator also supports `--reuse-native-from` for source-identity reanalysis.
