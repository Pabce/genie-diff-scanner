# Checked leptonic and inverse beta decay observables

The common compiler accepts the versioned `heading16-v1` manifests for
NuElectron, IMD annihilation, Strumia–Vissani, KLV oxygen and IBDXSecMap.
The older NuElectron and SV manifests retain their earlier compiler paths.

| Model | Checked observables | Physics XML |
| --- | --- | --- |
| NuElectron | Native `dSigma_dy`, `y_bin`, `dSigma_drecoil`, `recoil_bin`, `full_support_total`, `native_total`, `native_cut_total` | `WeinbergAngle` |
| IMD annihilation | Native `dSigma_dy`, `y_bin`, `dSigma_dlepton_energy`, `lepton_energy_bin`, `lepton_energy_angle_bin`, `full_support_total`, `native_total`, `native_cut_total` | Empty |
| Strumia–Vissani | `native_dSigma_dQ2`, `supported_dSigma_dQ2`, `Q2_bin`, `dSigma_dlepton_energy`, `lepton_energy_bin`, `lepton_energy_angle_bin`, `total` | Six SV form-factor controls |
| KLV O16 | `total` | Empty |
| IBDXSecMap | Observable of the resolved child | Resolved child's active selection |

Points lead with incident energy in GeV. Native y is dimensionless and
includes the outgoing lepton's rest mass in its energy. Electron recoil T is
kinetic energy. Annihilation and SV outgoing energy coordinates include rest
mass. One-dimensional y density and integrals have units GeV⁻². The
outgoing-energy densities have units GeV⁻³ and Q² density has units GeV⁻⁴.

Finite energy/cosine rectangles push forward the exact two-body curve. A
massive final-state lepton can have a turning point in its outgoing cosine.
The rectangle includes every selected interval on that curve. Annihilation
uses the factored forward discriminant and a signed polynomial comparison
to retain the extremely narrow cone near threshold. A rectangle of zero
width has zero measure. These bin APIs preserve the underlying delta
measure. They do not define an ordinary two-dimensional point density.

## Free-electron policy

`native_total` uses the literal cloned count, even if a nuclear interaction
asked for an assume-free electron. For a literal electron target the observed
zero is retained as a native diagnostic with `NATIVE_PLACEHOLDER`.
`native_cut_total` integrates the same ordered native limits with the
requested physical count restored. `full_support_total` instead integrates
the entire raw differential support. For NuElectron, that support can extend
below native y = 0. Native phase-space limits can be reversed at low energy
or immediately above the muon opening. The checked projections reject that
invalid ordered interval. The native observer retains the actual owning
scalar and its source-equivalent integration replay separately.

## IBD routing and the KLV table

SV native interactions require the matching free-ion encoding, H1 with an
electron antineutrino and the free-neutron ion with an electron neutrino.
Literal bare proton and neutron target codes resolve to A = Z = 0 in the
native target object and do not pass SV's process predicate. The stationary
physical outgoing projection applies the native Q² floor. Its raw native Q²
density retains the separate energy/threshold/assertion contract.

The KLV manifest requires the sealed native O16 table bytes. The
interpolation rule is the native ROOT default not-a-knot spline,
including its endpoint cuts. Native `XSec` is a placeholder and the
compiler exposes only `total`. An absolute asset path may be supplied
when using an installed package away from the checkout, provided the same
table hash is retained.

`resolve_ibd_map(spec, target)` returns the child and origin key before
compilation. `native_literal` is the default and follows the native
mismatch between Z insertion and PDG lookup. `isotope_z_corrected` is a
separate policy that searches Z when isotope mode is enabled and preserves
native first-insert ordering. Resolving a child preserves that child's
process and target validity. For example, selecting KLV by an oxygen Z key
does not make O17 a KLV physics target. A compiled map also exposes its
immutable `route` and the selected child's parameter defaults and registry.
The compiler validates the default and every canonical refinement the
native loader visits, including collision losers and refinements the literal
isotope lookup cannot select. It validates their declarations and assets
before evaluating applicability of the selected child. The pure selector
can inspect a route without making that constructibility claim.
A new model is compiled from each supplied map declaration. Reconfiguring a
mutable native object can retain old refinement entries after deletion, a
separate observed history dependence of the reference object.

## Operators and flux

Provide the complete active XML values and select any ordered, unique subset.
Zero-coordinate models and empty selections return the usual zero tangent
and empty Jacobian columns or adjoint. The checked interfaces retain status
validation in component sums. Fixed-support XML derivatives do not
differentiate fitted masses, source cuts or the physical angle geometry.

Use `compile_flux_mixture` with child totals or finite bins. The first child
coordinate is incident energy. Declare flux knots and known fixed energy
breaks, including openings and changes in the clipped bin edge. For KLV,
split at table knots and endpoints. Target weights count the child's declared
target units. The API checks every child before weighting and checks both
outer energy rules. It never creates an outgoing-angle observable for Bardin
or KLV.

[Original leptonic kernel guide](LEPTONIC_PORT.md) · [IBD kernel guide](IBD_PORT.md) ·
[Checked Bardin profiles](COMPILED_BARDIN.md) ·
[Heading 16 acceptance matrix](../../audit/heading-closure-2026-11-10/heading16-leptonic-ibd/ACCEPTANCE_MATRIX.md)
