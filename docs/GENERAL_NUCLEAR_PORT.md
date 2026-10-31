# General nuclear measures: first P12 slice

The standalone conditional LocalFGM and Bodek–Ritchie histogram measures are
implemented in `models/nuclear_general.py`. This is a first infrastructure slice,
not a general nuclear cross-section fold or closure of P12.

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
The p grid used to fill GENIE's histogram is `i*pmax/(N-1)`, whereas bin edges
are `i*pmax/N`. The final fill is overflow and excluded from normalization.
The implementation retains this distinction. Empty/invalid measures return an
invalid flag and NaNs; they do not silently acquire a p=0 atom.

The nuclear removal registry has a non-obvious native convention: entries are
inserted into a map keyed by Z, and the first isotope encountered for that Z
wins. `resolve_removal_energy` retains that convention and returns the actual
selected key. Equal XML key names in distinct resolved registries are not merged.

## Parameter and derivative domain

The static `HistogramSpec.nbins` must equal `int(1000*pmax)`. Both native default
maxima (LocalFGM 1 GeV and BR 4 GeV) lie on integer-topology boundaries. Values
there are supported, but a requested pmax derivative is rejected. Within an
open topology cell all normalization and bin edges remain differentiable inputs.
Derivative requests also reject kF/cutoff coincidences with fill abscissae.

For LocalFGM SRC, cutoff dependence remains live even between fill crossings
through the tail coefficient. For BR, cutoff changes only fill membership, so
its derivative is exactly zero between crossings and undefined at a crossing.
That is the native finite-histogram model, not an approximation that freezes an
XML parameter. Uncorrelated LocalFGM cutoff and MB parameters are inactive in
that selected branch. For removal-energy overrides, the native nonnegative clamp
is nonsmooth at zero; the current native derivative checks use positive offsets.

Density parameters are native hardcoded service constants, not recovered XML
controls. They are explicit optional numerical inputs for future work; no full
derivative qualification of target densities or radius-integrated measures is
claimed. Discrete target, model, removal and parameterization selectors are
separate from continuous fit coordinates.

## Native evidence

[Final comparison summary](../audit/full-port-execution-2026-10-31/nuclear/qualification-v4/summary.json)
records 61 native process cases. It verifies both species of He4, C12, O16,
Ar40, Fe56 and Pb208; radii 1.3 fm for the lighter targets and 3 fm for the
heavier targets, with additional C12 r=0 and 6 fm. Conditional source profiles
use G21's resolved **SuSA** Fermi table, SRC fractions 0, .12 and .2,
LocalFGM pmax 1/1.0005 GeV, BR pmax 4.0005 GeV, and an explicit positive
removal offset .0317 GeV. A BR parameterized Ar40-neutron case is separate.
These are sampled native validation points, not an unrestricted target/domain
qualification.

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
p/E/support checks and an analytic moving-interval derivative test; it does not
have an independently integrated native normalization comparison.

[The first failed comparison](../audit/full-port-execution-2026-10-31/nuclear/qualification/)
retains the incorrect test assumption that G21 uses the base Default kF table.
Native C12 kF=.228 exposed this immediately; G21 actually selects SuSA.
No native model was altered. The v2 campaign completed 57 cases in 23.44 s.
The final v3 audit reuses all 57 by exact binary/native/input/output identities,
adds four removal-derivative cases, and completes in 3.63 s. Individual receipts
retain timings and commands; no expensive physics artifacts were discarded.

[Identity receipt](../audit/full-port-execution-2026-10-31/nuclear/qualification-v4/identity.json)
locks native libraries/configuration/source/PDG data, adapter and module hashes.
[Runtime images](../audit/full-port-execution-2026-10-31/nuclear/runtime-libraries.json)
add hashes for 102 actual loadable images observed with DYLD_PRINT_LIBRARIES,
including ROOT/dependencies; system shared-cache images remain in the linked
runtime log. Native processes never supply production values or derivatives.

Thirteen focused tests cover invalid measures, exact interval/moment integrals,
XML selection, histogram topology boundaries, active coefficient dependence,
positive-removal support and the saved native receipt. A small
[CPU timing probe](../audit/full-port-execution-2026-10-31/nuclear/timing-scoped.json)
measures 1000-bin LocalFGM values/(pmax, cutoff, SRC) Jacobians at 17/23
microseconds and 4000-bin BR values/(pmax, cutoff) Jacobians at 43/60
microseconds after compilation; kF is held fixed in this timing probe. Compilation/first-call
costs are 34–63 ms. These conditional-array timings are not full-fold performance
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

## Remaining P12 tasks

1. Integrate the joint radius/momentum measure with moving histogram-shell
   boundaries and radius-dependent SRC normalization. Blind AD of fixed radial
   nodes is not qualified; the existing C12 uncorrelated fold remains intact.
2. Qualify positive-removal normalization and its derivatives against independent
   native integrals, then connect binding/boost/Pauli rules to model-specific
   nuclear folds. A conditional histogram does not establish a complete fold.
3. Resolve MB replacement physics explicitly. Native `MaxwellBoltzmannRemovalE`
   compares a dimensionful peaked expression to a unit-uniform variate; when it
   exceeds one the accepted distribution is saturated. The intended MB density
   and this sampling prescription differ. No sampler defect is copied into a
   claimed physics kernel, and `SRC-Ermv-C/sigma` are unsupported for this branch.
4. Port SpectralFunc, SpectralFunc1d and EffectiveSF with their joint asset and
   parameter contracts, then NuclearModelMap dispatch. They are not substituted
   by Fermi-gas approximations.
5. Resolve tune/target manifests and independently qualify every claimed full
   XML variation and nuclear-fold domain before any tune closure promotion.

## Independent integration review

The P12 follow-up preserves invalid-histogram and nonfinite-momentum status in
`bin_probability`, including lookups outside the nominal support. An invalid
measure cannot become an apparently physical zero. The new tests cover this
case; all 13 focused tests pass. The [v4 reanalysis](../audit/full-port-execution-2026-10-31/nuclear/qualification-v4/summary.json)
reuses and rechecks all 61 native cases under the updated module identity in
2.16 seconds. Their well-formed scientific values and gradients are unchanged.
