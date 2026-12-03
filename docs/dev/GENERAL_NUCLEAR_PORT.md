# General nuclear measures: first P12 slice

The standalone conditional LocalFGM and Bodek–Ritchie histogram measures are
implemented in `models/nuclear_general.py`. This is a first infrastructure slice,
not a general nuclear cross-section fold or closure of P12.

The subsequent [joint radial slice](NUCLEAR_RADIAL_PORT.md) adds moving LocalFGM
shells, ordinary volume vertices and independently normalized positive-removal
conditioning. The evidence and restrictions below describe the original
conditional slice; the radial report records its separate qualification.
The [LocalFGM NewQELXSec expectation](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/REPORT.md)
connects the radial and conditional laws to LS CC BBA07/Dipole binding,
boosts, Pauli blocking and checked value and derivative operators.
[EffectiveSF's histogram, channel and binding slice](EFFECTIVE_SF_PORT.md) is
also available with its own native fixtures and derivative scope.
[The 2D spectral-function slice](SPECTRAL_FUNCTION_PORT.md) adds exact C12/Fe56
external assets and the normalized correlated momentum/removal measure.

The native source is GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`:
`Physics/NuclearState/LocalFGM.cxx`, `FGMBodekRitchie.cxx`, `NuclearUtils.cxx`,
`NuclearModelI.cxx`, `FermiMomentumTable.cxx` and `FermiMomentumTablePool.cxx`.
These equations and conventions are attributed to the GENIE Collaboration.
The [GENIE copyright notice](https://genie-mc.github.io/copyright.html), checked
2026-10-31, describes partial GPLv3 distribution for small-scale academic use,
additional academic-use terms, and restrictions for other applications. This
local research port does not settle redistribution permissions or choose a
project license. No external tensor or PDF assets are imported by this slice.

## Implemented contracts

- Native MHO/helium and Woods–Saxon density services, preserving their rounded
  normalization constants, target defaults and species-dependent local kF.
- LocalFGM conditional finite histogram with SRC fraction on/off, live cutoff
  coefficient, live momentum maximum and normalized bin probabilities.
- Bodek–Ritchie conditional finite histogram, live kF, maximum and cutoff.
- Native Fermi-table XML input and exact-PDG/nearest-Z selection, with sorted-PDG
  tie breaking. Missing tables fail explicitly; native fallback to another named
  table must be resolved by the importer before calling the standalone reader.
- Wapstra and native parameterized binding-energy services, BR parameterized kF,
  and deterministic LocalFGM momentum-dependent removal energies.
- Exact uniform-within-bin interval probabilities and momentum moments. The
  positive-removal rejection condition clips bin intervals before renormalizing;
  it preserves the p/removal-energy correlation and moving cut endpoint.

LocalFGM needs a specified radius, target and hit species. Its `Histogram.masses`
are dimensionless probabilities, not dP/dp and not a nuclear cross section.
The p grid used to fill GENIE's histogram evaluates `dp=pmax/(N-1)` then
`p=i*dp`, whereas bin edges are `i*pmax/N`. In exact arithmetic the final fill
is overflow. Native double rounding can put it just below pmax, retaining it in
the last regular bin. This matters in core-only configurations: at pmax=.1005
GeV, the native last-bin mass is .02984924623115578. JAX barriers on both the
division denominator and divided step preserve the native operation order under
JIT; a barrier on the step alone permits reciprocal multiplication with different
rounding. Eager and compiled values are independently checked. Empty/invalid measures return an
invalid flag and NaNs; they do not silently acquire a p=0 atom.

The nuclear removal registry has a non-obvious native convention: entries are
inserted into a map keyed by Z, and the first isotope encountered for that Z
wins. `resolve_removal_energy` retains that convention and returns the actual
selected key. Equal XML key names in distinct resolved registries are not merged.
When no eligible entry exists, the source Wapstra service supplies the signed
resolved value and there is no removal XML coordinate.

## Parameter and derivative domain

The static `HistogramSpec.nbins` must equal `int(1000*pmax)`. Both native default
maxima (LocalFGM 1 GeV and BR 4 GeV) lie on integer-topology boundaries. Values
there are supported, but a requested pmax derivative is rejected. Within an
open topology cell all normalization and bin edges remain differentiable inputs.
Derivative requests also reject kF/cutoff coincidences with fill abscissae.
The filled endpoint is included when rounding places it in a regular bin.
When the endpoint can carry mass, pmax derivatives are explicitly unavailable:
its floating-point bin membership can flip inside a fixed bin-count cell.
The recorded original tail-zero pmax derivative profiles remain qualified.

Core-only native histograms with kF>=pmax are supported, including BR kF=pmax
without evaluating its inactive singular tail coefficient. LocalFGM also permits
cutoff<=kF with SRC fraction below one: normalization cancels its residual core
coefficient. Empty SRC=1 cores remain invalid. BR retains the native source
assertion cutoff<pmax; LocalFGM permits cutoff=pmax. Positive-removal conditioning
requires finite offset and, in the momentum-dependent branch, finite positive
kF and mass. Malformed active inputs yield NaN weights and normalization; inactive
kF/mass inputs in the constant-removal branch do not affect the measure.

For LocalFGM SRC, cutoff dependence remains live even between fill crossings
through the tail coefficient. For BR, cutoff changes only fill membership, so
its derivative is exactly zero between crossings and undefined at a crossing.
That is the native finite-histogram model, not an approximation that freezes an
XML parameter. A LocalFGM profile with no occupied SRC tail has a zero cutoff
column between fill crossings. The MB shape is active only when the selected
law replaces removal on nonzero latent probability. For removal-energy overrides,
the native nonnegative clamp
is nonsmooth at zero; the current native derivative checks use positive offsets.

Density parameters are native hardcoded service constants, not recovered XML
controls. They are explicit optional numerical inputs for future work; no full
derivative qualification of target density coefficients is claimed. Moving
radius-integrated measures are covered separately in the radial report.
Discrete target, model, removal and parameterization selectors are
separate from continuous fit coordinates.

## Native evidence

[Final comparison summary](../../audit/full-port-execution-2026-10-31/nuclear/qualification-v6/summary.json)
records 75 native process cases. The original 61 verify both species of He4, C12, O16,
Ar40, Fe56 and Pb208; radii 1.3 fm for the lighter targets and 3 fm for the
heavier targets, with additional C12 r=0 and 6 fm. Conditional source profiles
use G21's resolved **SuSA** Fermi table, SRC fractions 0, .12 and .2,
LocalFGM pmax 1/1.0005 GeV, BR pmax 4.0005 GeV, and an explicit positive
removal offset .0317 GeV. A BR parameterized Ar40-neutron case is separate.
These are sampled native validation points, not an unrestricted target/domain
qualification.

Fourteen additional C12-proton cases cover core-only histograms at pmax .2005
GeV, BR kF=pmax, an absent LocalFGM SRC tail at cutoff .15 GeV, and both models'
rounded-in endpoint at pmax .1005 GeV/cutoff .09 GeV. Native finite differences
at two steps verify that core-only SRC fraction and BR kF are inactive after
normalization. Their pmax derivatives are not promoted.

The maximum bin-mass discrepancy is 5.56e-17, maximum density/binding/kF scalar
relative discrepancy 3.3e-16, and maximum sampled removal-energy discrepancy
9.8e-17 GeV. All native histograms normalize within 1e-12. The declared gates
were 1e-13 absolute bin mass, 1e-12 relative service value, and 2e-8 absolute
native finite-difference derivative error.

Every active histogram XML control in these slices is checked against fresh
native finite differences at steps 1e-6 and 3e-7: LocalFGM pmax, cutoff, SRC
fraction; BR pmax, cutoff and the C12 proton Fermi-table entry. The comparison
includes the full bin vector and exact second moment. Active removal-energy
shift derivatives use native generated p/E pairs with identical seed and the
unrejected momentum-dependent branch. The positive-removal branch has native
p/E/support checks and an analytic moving-interval derivative test. Independent
native normalization and all active derivatives of that conditioning are now
covered in the separate radial qualification.

[The first failed comparison](../../audit/full-port-execution-2026-10-31/nuclear/qualification)
retains the incorrect test assumption that G21 uses the base Default kF table.
Native C12 kF=.228 exposed this immediately; G21 actually selects SuSA.
No native model was altered. The v2 campaign completed 57 cases in 23.44 s.
The final v3 audit reuses all 57 by exact binary/native/input/output identities,
adds four removal-derivative cases, and completes in 3.63 s. Individual receipts
retain timings and commands; no expensive physics artifacts were discarded.

[Identity receipt](../../audit/full-port-execution-2026-10-31/nuclear/qualification-v6/identity.json)
locks native libraries/configuration/source/PDG data, adapter and module hashes.
[Runtime images](../../audit/full-port-execution-2026-10-31/nuclear/runtime-libraries.json)
add hashes for 102 actual loadable images observed with DYLD_PRINT_LIBRARIES,
including ROOT/dependencies; system shared-cache images remain in the linked
runtime log. Native processes never supply production values or derivatives.

Twenty-three focused tests cover invalid measures, exact interval/moment integrals,
XML selection, histogram topology boundaries, active coefficient dependence,
positive-removal support and the saved native receipt. A small
[CPU timing probe](../../audit/full-port-execution-2026-10-31/nuclear/timing-v2.json)
measures 1000-bin LocalFGM values/(pmax, cutoff, SRC) Jacobians at 12/33
microseconds and 4000-bin BR values/(pmax, cutoff) Jacobians at 20/78
microseconds after compilation; kF is held fixed in this timing probe. Compilation/first-call
costs are 33–61 ms. These conditional-array timings are not full-fold performance
qualification and do not replace broader production benchmarks.

Reproduce the native audit from the existing local linker receipt:

```sh
.venv/bin/python scripts/build_nuclear_general_reference.py
.venv/bin/python scripts/validate_nuclear_general.py --output out/nuclear-new
# Resume only exact identities; independently reuse native outputs when the
# analysis changes but native binary/config/assets and case inputs do not:
.venv/bin/python scripts/validate_nuclear_general.py --output out/nuclear-new --resume
.venv/bin/python scripts/validate_nuclear_general.py --output out/nuclear-reanalysis \
  --reuse-native-from out/nuclear-new
.venv/bin/python -m pytest -q tests/test_nuclear_general.py
```

## LocalFGM and remaining P12 integrations

1. The [LocalFGM NewQELXSec fold](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/REPORT.md)
   connects the qualified radial measure to the resolved LS CC binding, boosts,
   Pauli blocking and standalone checked operators. Other initial-state measures,
   including EffectiveSF, require their own model-specific integrations.
2. The LocalFGM NewQELXSec expectation provides the versioned
   [native accepted replacement law](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/mb-native-policy.md).
   The law includes saturation, live `SRC-Ermv-C` and `SRC-Ermv-sigma`, and
   ForcePositive precedence. Its derivation identifies the sampling prescription
   and the distinct unsaturated Maxwell–Boltzmann distribution. The original
   conditional histogram and radial-moment APIs retain their own scopes.
3. The [NuclearModelMap dispatch](NUCLEAR_MODEL_MAP_PORT.md) now preserves
   native child/key selection and each probability measure. Its remaining work
   is connecting model-specific inclusive folds. The [SF1d public probability/removal
   profile](SPECTRAL_FUNCTION_1D_PORT.md) now preserves its exact spline wrapper
   and live cutoff/normalization, but its native generated-state measure remains
   unqualified because the rejection ceiling is too low. The 2D SpectralFunc
   has separate native joint-measure qualification with exact external assets.
   No remaining model is substituted by Fermi-gas approximations.
4. Resolve tune/target manifests and independently qualify every claimed full
   XML variation and nuclear-fold domain before any tune closure promotion.

## Independent integration review

The P12 follow-up preserves invalid-histogram and nonfinite-momentum status in
`bin_probability`, including lookups outside the nominal support. An invalid
measure cannot become an apparently physical zero. The new tests cover this
case; all 13 focused tests pass. The [v4 reanalysis](../../audit/full-port-execution-2026-10-31/nuclear/qualification-v4/summary.json)
reuses and rechecks all 61 native cases under the updated module identity in
2.16 seconds. Their well-formed scientific values and gradients are unchanged.

The subsequent independent review added finite conditioning guards, core-only
values and exact native endpoint rounding. Its v5 campaign reused all 61 cases
and added 14 in 7.89 seconds. The final v6 reanalysis reused all 75 native outputs,
verified the recorded runtime library hashes, and rechecked values/derivatives
under the final module identity in 2.70 seconds. Final focused tests pass 23 cases.

## ROOT lookup follow-up

Native ROOT 6.40 `TAxis::FindBin` computes the uniform bin width first and
corrects a rounded index against neighboring width-multiple boundaries. The
previous scaled-floor lookup differed at a few internal bin-edge ULPs. The
[lookup-only repair](../../audit/full-port-execution-2026-10-31/nuclear-lookup/qualification-v4/summary.json)
now matches 30,901 native probes exactly in eager and compiled execution,
including signed zero and its subnormal neighbors. Histogram fill masses and
interval integrals are unchanged. The [v8 conditional replay](../../audit/full-port-execution-2026-10-31/nuclear/qualification-v8/summary.json)
reuses all 75 native cases, and the [dependency bridge](../../audit/full-port-execution-2026-10-31/nuclear-lookup/dependency-bridge.json)
proves that every other definition consumed by the radial, EffectiveSF, SF1d
and CEvNS kernels is unchanged. Original C12 modules are untouched. The cited
conditional-array timings above are historical measurements of the unchanged
histogram construction; they do not benchmark the new lookup.

## Positive-removal clipping under compiled AD

Two operation-order barriers now keep the clipped endpoints separate from
their subtraction. Previously, JIT compilation of reverse AD could reassociate
an exactly empty clipped interval into a negative width of order 5.4e-17 GeV
and a negative bin mass of order 1.8e-17. Strict downstream measure validation
correctly rejected those results. This repair preserves exactly empty bins;
it does not clamp a signed density or change the conditioning law.

The [source bridge and reproduction](../../audit/full-port-execution-2026-10-31/nuclear-positive-clip/qualification-v1/seal.json)
prove that every other module definition is unchanged and that removing only
the two barriers reproduces the previous helper's AST. The cached 75-case
native conditional replay passes, and 48 focused conditional/radial/Gaussian
quadrature tests pass. Historical native histogram and lookup receipts retain
their original source identities; the bridge binds them to the new module.
The [Gaussian histogram rule](NUCLEAR_HISTOGRAM_QUADRATURE.md) separately
checks the live conditioned measure and its smooth-control derivatives.
