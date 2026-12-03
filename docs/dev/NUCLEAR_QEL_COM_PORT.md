# Fixed nuclear-state CC QE COM kernel

This slice ports the native NewQEL/LS charged-current COM **integrand** at a
specified nuclear state. It is not yet a nuclear total, a tune-wide QE model,
or a statement that the event sampler follows the same averaging measure.
The pure JAX/x64 API is `nuclear_qel_com.differential`; its `Prediction` has one
explicit component and `.total` is a scalar at one state and angular point.
The measure is dσ/(d cosθ* dφ*) in GeV⁻² per nucleus. Species multiplicity is
already included; an angular integral must not insert another factor of 2π.

The reference calls unchanged linked `BindHitNucleon` and
`ComputeFullQELPXSec` with a supplied momentum and removal energy. It constructs
a fresh direct LS/Dipole model with BBA07 elastic factors after the G21 tune
bootstrap. This explicit model fixture does not establish G21 tune closure.
GENIE source, build, loaded images, resolved registries, XML and actual PDG
catalogue/fallback are locked in each receipt. GENIE and scanner are read only.

## Native equations and domains

`QELUtils.cxx` defines the four implemented binding choices:
`UseNuclearModel`, `UseGroundStateRemnant`, `OnShell`, and
`ValenciaStyleQValue`. Nuclear/remnant/isobar masses and local Fermi momenta
are explicit state inputs. Only inputs consumed by the selected binding or
Pauli branch must be finite. Invalid off-shell states are reported invalid;
they are not silently removed or renormalized.

The native COM frame uses the total incoming four-momentum, including the
moving, possibly off-shell initial nucleon. The native rotation from +z to
the COM boost direction and its chosen zero-boost/negative-z axes are preserved.
The lepton/recoil momenta follow exact two-body kinematics. Weak Q² support uses
the struck-nucleon rest-frame energy and its off-shell invariant mass, with
the pinned native Q² minimum of 1e-4 GeV². Threshold and support cuts remain
sharp. Below-threshold states contribute zero and have zero derivatives within
the open below-threshold domain.

`LwlynSmithQELCCPXSec::FullDifferentialXSec` evaluates the vector/axial form
factors at the de Forest Q²-tilde. Its form factors use the on-shell hit mass;
its hadronic coefficients use the mean initial/final nucleon mass. The full
five-term Lorentz contraction retains the native neutrino/antineutrino sign,
Cabibbo factor, rate scale and species count. The native energy delta factor
is algebraically `p* E_lepton E_recoil / sqrt(s)`; cancellation against the
prefactor preserves the exact flux without an artificial inactive division.

Bound states apply q0-tilde>0 and optional final-state Pauli blocking. OnShell
sets the native assume-free behavior, bypassing those two nuclear vetoes while
retaining the nuclear species count. Q²-tilde>0 applies in every binding mode.
Pauli kF is explicitly supplied from the resolved native Pauli service. That
service's model-type dispatch must not be inferred from a target-specific map
refinement when constructing a future nuclear fold.

The continuous XML tree has 42 coordinates: 38 BBA07 controls, axial mass and
normalization, Cabibbo angle and CC rate scale. Binding choice, probe/species,
and Pauli enablement are discrete. All numerical state and kinematic values
remain live. The shared dipole helper preserves the smooth zero-mass limit at
positive Q²; the joint zero-mass/zero-Q² point remains undefined. A zero proton
magnetic moment remains invalid for the native BBA07 Gmn expression.

Exact Q², Q²-tilde, q0-tilde, threshold, Pauli and angular endpoints have
unqualified two-sided derivatives. The Valencia remnant clamp equality and
native rotation-axis singularities at zero boost and negative-z boost also
return `UNDEFINED_DERIVATIVE`. Raw fixed-point numerical errors are unavailable
(`NaN`), not asserted zero. Arbitrary FF pole/singular parameter choices are
not qualified; a nonfinite evaluated rate is invalid rather than an OK value.

## Evidence

The final cached native replays are linked in
[the fixed-state seal](../../audit/full-port-execution-2026-10-31/nuclear-qel-com/seal.json).
The source-locked fixture contains 576 points for all six C12 neutrino and
antineutrino probes, Ar40 muon probes of both signs, all four binding modes,
three momentum vectors, three angular choices, and Pauli enabled/disabled.
The largest relative value discrepancy is below 2e-14. Independent auxiliary
checks cover bound energy/removal, outgoing four-vectors, true and effective
transfer and the energy delta factor. The Q²-support service also carries the
separate free-weak native limit validation.

A separate 608-point edge campaign covers E=.01,.05,.12,.5,3,10 GeV, open
threshold/support sides, all six C12 probes, and negative-z/zero COM boosts.
The maximum relative value discrepancy is below 6.2e-14. Native auxiliary
momenta are not compared for below-threshold states, where the native routine
returns before constructing them.

Every one of the 42 XML coordinates has independent native centered finite
differences at two steps, across ten C12/Ar40 fixed states and all four binding
modes. The maximum derivative residual scaled by the nominal rate is below
2.9e-8. Seven continuous geometry/state coordinates (three momentum components,
removal energy, incident energy, cosθ* and φ*) each have two-step independent
native differences across the same ten states; the largest scaled residual is
below 2e-9. These are sampled interior neighborhoods, not global guarantees.

## Remaining integration work

Next is deterministic angular integration with moving native Q², effective
transfer and Pauli boundaries, followed by the LocalFGM radial/momentum/
orientation measure. Its independent native projection, refinement, active
XML derivatives and numerical status remain required. No nuclear total or
native `NewQELXSec::Integral` equivalence is promoted by this fixed-state slice.

The native integral averages the complete angular integral over every sampled
initial nuclear state; below-threshold states contribute zero. It does not
condition that average on successful scattering. Above its configured nuclear
influence cutoff it still samples removal energy at radius zero and then sets
momentum to zero. This is not automatically a free-nucleon profile.

The event generator instead redraws an initial momentum per rejection attempt,
samples cosθ* uniformly over a state-dependent truncated interval, and accepts
using the raw differential cross section. Its proposal width therefore enters
the generated state law differently from the native integral average. A future
fold must declare its measure and keep this discrepancy separate; it must not
copy the proposal defect as a physics normalization.
