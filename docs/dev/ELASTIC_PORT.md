# Elastic form factors and first free-target slice

Implementation package P10 and the EM part of P11, 2026-10-31. This is a
source-locked partial delivery, not full P10/P11 or tune closure. The existing
C12 APIs and controls are unchanged.

The standalone JAX/x64 implementation supplies six elastic providers (Dipole,
Galster, BBA03, BBA05, BBA07, z expansion), three axial providers (dipole, running
axial mass, z expansion), and a free-nucleon Rosenbluth density/elastic measure.
Every implemented continuous XML dependency is an explicit dictionary entry;
model selectors, isoscalar choice, z order and Q4limit are discrete options.
The native resolved vector element spelling is `QEL-Z_AP-0`, etc. There are
133 consumer/key coordinates across the nine tested providers, including keys
shared by several consumers. This count is not 133 independent tune controls.

The primary evidence is [correct-target form-factor validation](../../audit/full-port-execution-2026-10-31/elastic/full-v2/summary.json)
and [free Rosenbluth validation](../../audit/full-port-execution-2026-10-31/elastic/rosenbluth-v2/summary.json).
Each directory has a runtime/source identity plus atomic, hash-verified compressed
native outputs and request receipts. The new adapter calls native public models;
production modules never import GENIE or ROOT. No event samples or fits are used.

## Source contracts preserved

- Dipole EL reads **QEL-Mv**, despite the `EL-Mv` wording in its XML comment.
- Galster reads optional `isIsoscalarNucleon`; when enabled its mass is the
  average of the resolved PDG proton/neutron masses. It is a discrete branch.
- BBA03 retains its continuous but generally nonsmooth Gep join at `BBA03-Q2Max`.
  The join coordinate remains active above the boundary. Gradients exactly on
  the join are not promoted as two-sided derivatives.
- BBA07 uses `Constants.h` proton/neutron masses, not arbitrary hit-target mass.
  Its native constants are 0.938272081 and 0.939565413 GeV. All 28 Lagrange-node
  values and eight rational coefficients remain live, along with both moments.
- The z expansion recomputes the normalization and optional Q4 constraint
  coefficients inside AD. The implementation solves the five linear constraints
  directly, independently of the native closed expressions. `T0`, `Tcut`, every
  input coefficient and the zero-transfer normalizations stay connected.
- Running axial mass uses `Ma*(1+E0/E)` only for A>2; the free/deuteron `E0`
  derivative is genuinely inactive. Both target branches are in the fixtures.
- `kIAssumeFreeNucleon` causes Rosenbluth to return **before** its EM scale.
  An actual free p/n target without that flag retains `QEL-EM-XSecScale`.
- Native free targets use ion IDs **1000010010/1000000010**, with hit PDGs
  2212/2112. The reference adapter rejects invalid native targets.

## Qualification and limitations

For form factors the native samples use Q² = 0, 1e-5, .02, .12, .7, 1.5, 6.1,
10 GeV²; proton/neutron hit masses; electron/positron probes; and free/C12
contexts. Every active XML coordinate is compared against fresh native processes
at two centered steps. The fixed value gate is rtol=5e-10, atol=3e-11; the scaled
coordinate derivative gate is rtol=1e-4, atol=2e-6. Steps are conditioned on local
response sensitivity for tiny high-power polynomial coefficients. Failed larger
step trials remain in the earlier `full/` evidence. These are sampled local
parameter neighborhoods, not a proof for arbitrary coefficient vectors or a
continuous global validity envelope.

The default axial/elastic z configurations have Q4limit=true. False-Q4limit and
Galster's isoscalar alternative have native **value** checks; their full native
XML derivative grids remain open. Other z polynomial orders are implemented
through their static shape but have not been independently native-qualified.

The native ZExpEL default cannot load: it requires `QEL-Gep0`, `QEL-Gmp0`,
`QEL-Gen0`, `QEL-Gmn0`, none of which occurs in the pinned XML. The failed native
log is retained in `nominal/cache/`. ZExpEL validation therefore uses a declared
direct-model fixture setting these to 1, 2.793, 0, -1.913042. This does not close
any default tune or silently supply missing imported parameters.

The Rosenbluth/BBA07 slice checks 50 points for e-/e+ and free p/n at beam
energies .3, 1, 3 GeV, with three interior Q² fractions and explicit sides of
both the .02 GeV² cut and the native upper support. All 39 continuous XML
coordinates (38 BBA07 plus rate scale) have two-step independent native FD
checks. Four bin comparisons use p/n at E=2 GeV, Eprime in [.9,1.5] GeV,
full cosine range, and independently sampled native Q² densities with 32/64
Gauss nodes. Values use rtol=2e-12, atol=1e-16 in natural units; each scaled
XML derivative difference divided by max(abs(nominal),1e-12) must be below 2e-6.

Rosenbluth's formula internally treats the lepton as massless, whereas native
`KPhaseSpace` applies its massive `electromagnetic::InelQ2Lim_W` prescription.
Both are reproduced separately. The default electron mass is the pinned PDG
value 0.0005109989461 GeV; callers may pass the resolved reference value. A
follow-up corrected the earlier rounded 0.00051099895 default. Because boundary-sample coordinates are generated from that mass, their exact
input identities changed slightly; 157 refreshed native configurations passed,
while four unchanged bin configurations resumed from verified checkpoints. That native upper limit is slightly different
from exact two-body kinematics. `rosenbluth_dq2` is the native natural-coordinate
contract. `elastic_energy` and `rosenbluth_elastic_measure` use exact two-body
lepton kinematics to project that density; the result is
`delta(Eprime-Eelastic)*dσ/dcosine`, not a finite ordinary two-dimensional point
density. The physical projection is checked by energy-momentum identities and
independent native Q²-bin integration; it is not claimed to reproduce a separate
native outgoing-angle projection API. Natural units are GeV^-4 for dσ/dQ² and
GeV^-2 for integrated bins or dσ/dcosine. The latter includes azimuth; divide
by 2*pi for dσ/dΩ.

Checked evaluation returns physical zero outside native support. Malformed
inputs return NaN, not zero. A follow-up fixes nonfinite bin coordinates
previously masked as an empty interval; finite checks cover all energies, masses,
bounds, couplings, scales and cuts before an empty interval is accepted. An explicit unchecked kernel is available only as
a formula diagnostic; its forward singularity and exact massless backward
endpoint are not qualified. Negative rate scales are outside the declared
physical adapter domain. A zero proton magnetic moment preserves the native undefined Gmn in BBA07
and the undefined high-Q² Gep branch in BBA03 (q>Q2Max only), rather than
continuing cancelled algebra through 0/0. The independent review probe is
[retained](../../audit/full-port-execution-2026-10-31/review-core/mup-zero-native.jsonl).
Coefficient poles, BBA03 join coincidences, BBA07
Q²-coordinate derivatives at zero, and competing bin-boundary coincidences
need separate domain treatment. Native total `Integral()` parity is unqualified.

`transverse_enhancement` provides the pure already-resolved A/B equation with
analytic tests, including the nonzero amplitude derivative at A=0, B!=0.
Subsequent [LS/MK provider and native isotope/range-map qualification](QEL_FORM_FACTORS_PORT.md)
checks all 91 selected provider-coordinate occurrences and eight TE map
coefficients. The [free weak natural-Q² profiles](FREE_WEAK_PORT.md) and
[free COM profile](FREE_WEAK_COM_PORT.md) also have separate receipts. Those
certificates retain their own selectors, consumers and numerical limits;
broader TE composition, alternate providers, nuclear folds and whole-tune
closure are not inferred from them.

## Generated Ahrens outgoing bins

For an explicit radius-dependent Pauli gate on a radius-independent
initial state, the generated energy-bin adapter integrates the
projected outgoing-energy density. The optional
`fold.outgoing_rule = {"coarse": 48, "fine": 64}` sets separate orders
for that outer integral. Without this field, it uses the transfer orders
from the two declared fold rules. The pair must increase and both value
and selected derivatives must pass their existing refinement gates.

The opt-in `fold.outgoing_chart = "lab_transfer"` uses the isotropic
laboratory transfer for massless Ahrens bins with ground-remnant BR
binding and a uniform-volume Local Pauli gate. It recomputes the
outgoing contacts from the current histogram, phase-space and Pauli
boundaries. An R0-only derivative keeps numerical contact placement
fixed and differentiates the physical radial probability. The
[linked C12 rectangle](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-pauli-lab-transfer-public-receipt.json)
checks that selected radius column and all public derivative products.

The same chart supports the independent-removal LocalFGM ground-remnant
profile with analytic local suppression and the uniform-volume
vertex rule. It resolves the native suppression joins in Q² and the
changing momentum bounds at each outgoing energy. An accepted
stationary state uses the existing fixed-state response. The
[linked LocalFGM SRC rectangle](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-src-lab-transfer-public-receipt.json)
qualifies the selected positive-SRC fraction through both native
steps and all public products. The
[uniform-volume radius rectangle](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-radius-lab-transfer-public-receipt.json)
checks the distinct LocalFGM R0 derivative using linked terminal shells
and an independently refined outgoing-energy rule. The audit also records
[passing radial, momentum and combined refinements](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-radius-lab-transfer-full-refinement-receipt.json).

The same outgoing-density chart also accepts the C12 LocalFGM
correlated momentum-dependent binding with ForcePositive enabled and
Maxwell–Boltzmann replacement disabled. The linked comparison uses
the original clipped momentum distribution at each radius. Both
signed removal steps and all checked derivative products pass for
the positive-SRC fixture. [Correlated removal rectangle](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-coupled-lab-transfer-public-receipt.json)

The opt-in `fold.outgoing_chart = "lab_transfer_state"` integrates E′
inside each fixed initial state. At positive momentum it splits the
laboratory transfer ring at the exact per-state angular and recoil
contacts. At zero momentum it uses the stationary Q² rectangle.
The linked C12 LocalFGM SRC=0 comparison at uniform-volume R0 = 4 fm
retains both the accepted zero-momentum atom and the nonempty
momentum states. The checked selected R0 derivative passes two
native terminal-shell steps. The active SRC derivative at its onset
has a separate boundary status. [SRC=0 rectangle and operators](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-atom-rectangle-public-receipt.json)
[Stationary and continuum contact derivation](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/LOCAL_ATOM_RECTANGLE.md)

For C12 BR ground-remnant binding, `lab_transfer_state` also supports
an explicitly selected radius-independent named Pauli table and the
assume-free Ahrens rate. The fixed-state outgoing ceiling changes
with the native recoil Fermi cell. The full original histogram
normalization survives the veto. Linked comparisons cover the SuSA
neutron cell tied across generation and PauliBlocker, and the separate
SuSA generation and Default Pauli neutron cells. Both signed steps
per selected cell, paired rules, and all public derivative products
pass. [Named and tied cell rectangle](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-br-named-pauli-rectangle-public-receipt.json)
[Pauli-angle contact derivation](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/BR_NAMED_PAULI_RECTANGLE.md)

The optional suppression roundoff qualification preserves the raw
analytic value and derivatives in the equal-species terminal tail.
Its existing binary64 tolerance applies only where the source
recoil intervals prove the upper bound of one. [Native tail witness](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/LOCAL_RQEFG_TERMINAL_TAIL.md)

A strict separation between the valid laboratory angle interval and
the hit-state transfer interval gives a physical zero with zero local
derivative. An exact interval contact retains its derivative status.
Nonfinite or reversed angle bounds fail input validation. The linked
projection evidence and remaining XML checks are tracked in the
[heading 8 audit](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/REMAINING_SOURCE_GATES.md).

## Reproduce and resume

```sh
.venv/bin/python scripts/build_elastic_reference.py
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_elastic_form_factors.py \
  --output out/elastic-new
GENIE=/Users/pbarham/opt/genie-dev .venv/bin/python scripts/validate_elastic_form_factors.py \
  --output out/rosenbluth-new --rosenbluth-only
.venv/bin/python -m pytest -q tests/test_elastic_form_factors.py tests/test_free_elastic.py
```

The build wrapper reuses the recorded local native compiler/link flags. The
validation rejects ambient GXMLPATH/PDG/reweight overrides. Every changed native
parameter vector gets a new process; the resolved registry, XML search order,
input points, loaded libraries and elapsed time are retained. Completed native
configurations resume only on exact request/runtime identity and output hashes.
Meaningful stdout updates occur every ten new configurations. Each raw result
is atomically saved before its receipt; interrupted raw outputs are preserved.
Production Python changes trigger recomputation of comparisons but do not alter
native inputs. No multiworker benchmark is launched by this script.

Earlier `pilot/`, `nominal/`, `full/`, `rosenbluth/` and `backward-endpoint/`
evidence is **unpromoted**: the direct adapter initially supplied hit PDGs as
native target IDs. The FF hit-mass algebra matched, but the Rosenbluth target
multiplicity was zero; this was caught by the independent native comparison
before promotion. `full-v2/` and `rosenbluth-v2/` use valid ion encodings and a
reference adapter that rejects the original mistake. Failed coarse FD trials
are also retained, with their unchanged gates and corrected step procedure.

The physics equations follow the pinned GENIE sources under
`src/Physics/QuasiElastic/XSection` and `Framework/Utils/KineUtils.cxx`, with
source hashes in each identity. Original GENIE code credits include
C. Andreopoulos, I. Kakorin, K. Kuzmin, V. Lyubushkin, V. Naumov, A. Meyer,
K. Borah and B. Coopersmith. GENIE headers refer to
http://copyright.genie-mc.org; local license/distribution clearance remains a
repository-level open task. Native implementations or data payloads are not
redistributed here; this is local independent numerical implementation and
reference-output evidence, with no publication authorized.

## Bound-state outgoing projections

The explicit `fold.outgoing_chart = "lab_transfer_state"` selector supports
the C12 massless Ahrens outgoing-energy density and finite energy–angle
rectangle with BR momentum-dependent removal or the two EffectiveSF
initial-energy channels. Its energy panels use the live held-state hit
energy and exact triangle contacts.

The BR removal offset and independent Default neutron suppression cell
pass two linked GENIE steps on both outgoing observables, paired
quadrature, and public value, Jacobian, JVP and VJP. The native BR
histogram retains its separate SuSA generating cell.
The [rectangle review](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/root-br-bound-rectangle-review-v1.json)
and [outgoing-density review](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/root-br-bound-density-review-v1.json)
record the selected source scope.

The EffectiveSF two-channel projection passes every active generating
coordinate with ordinary and TE-enabled channel selection. The twelve
TE-enabled coordinates and eleven ordinary coordinates have independent
native two-step columns on both observables and all public derivative
products. The cutoff derivative is zero within fixed native-fill cells. Histogram topology, channel fallback, zero binding and
support contacts retain their domain guards. The outgoing-density
momentum-maximum check required independently refined per-bin momentum
quadrature. Its earlier failed rules remain recorded.
The [independent review](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/root-effective-bound-projections-review-v1.json)
reconstructs the native histogram, both initial energies and signed
per-channel response sums. The [source proof](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/BOUND_ELASTIC_PROJECTIONS.md)
defines the supported projection geometry. Same-LocalFGM explicit Pauli
projection qualification remains open.

The generated LocalFGM adapter also admits enabled Maxwell–Boltzmann
replacement when the source never enters its negative-original-removal
branch. Linked native flag-off/flag-on/extreme-center-and-width comparisons
preserve the actual states and all three binding responses. The correlated
zero-original-removal guard treats changes that open replacement support as
a derivative boundary. Interior cutoff and SRC-weight changes retain their
fixed-support derivatives. Native registry validation still requires positive
SRC removal width whenever SRC fraction is positive. Active replacement with
positive momentum support retains its binding-specific invalid disposition.
The [applied source bridge](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/inactive-mb-applied-source-bridge-v1.json)
records the independently reviewed predicate and current checks.

The generated Ahrens NC total supports LocalFGM state-shape derivatives with
explicit local Pauli blocking, uniform-volume vertices and ground-remnant
binding. At each radius the incoming momentum rule splits at the recoil
sphere's contacts with the transfer floor and the backward lepton boundary.
The public JVP and VJP check the complete selected Jacobian before contraction.
For a 1.2 GeV neutrino on a C12 neutron, the eleven-column comparison includes
two independent native stencils for the vertex radius. The other ten columns
use the linked source-law and elementary-rate evidence and independent
quadrature refinement. [Native reconstruction and public products](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/root-local-pauli-total-native-review-v1.json)

The historical QELXSec integrator now supports an outgoing energy density
and finite energy or energy-angle bins for a stationary free nucleon. The
density multiplies the historical Q² cross section by the Jacobian
`2 M_initial`. The angular bins integrate the full azimuth and retain both
kinematic branches for a massive outgoing lepton. For the named
`DipoleAndOldIntegrator` profile, the 42-coordinate public Jacobian and
both derivative products passed for muon neutrinos, muon antineutrinos
and tau neutrinos. A separate reconstruction in the centre-of-momentum
frame verified 6,954 native GENIE evaluations and checked two finite
steps for each of three XML parameters. [Native reconstruction](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/root-stationary-historical-native-review-v1.json)

For a supplied moving nucleon, the historical charged-current adapter accepts
`legacy_qel_fixed_state_dSigma_dEprime`, `legacy_qel_fixed_state_lepton_energy_bin`
and `legacy_qel_fixed_state_lepton_energy_angle_bin`. Supply the beam energy,
the three components of hit momentum, the hit energy and its radius, followed
by the outgoing energy or bin edges. The angular bounds are laboratory
cosines. The adapter projects the historical differential rate over the
uniform hit-rest azimuth. If the total laboratory momentum vanishes, the
outgoing energy has a delta distribution. Use a finite energy bin there.
The moving carbon-12 neutron reference at 1.2 GeV covers all 44 active
coordinates in the live Jacobian and its forward and reverse products.
The energy density and both finite bins were also reconstructed from
the linked historical cross section in the overall centre-of-momentum frame.

The historical charged-current nuclear average exposes
`legacy_qel_nuclear_dSigma_dEprime`, `legacy_qel_nuclear_lepton_energy_bin`
and `legacy_qel_nuclear_lepton_energy_angle_bin`. The C12 Bodek–Ritchie
profile at 1.2 GeV passed all 47 selected columns and both derivative
products for these three observables. The 0.4–1.05 GeV energy bin with
cosine bounds −0.6 and 0.95 gives 9.4134433240e−11 GeV⁻². Independent
native integration with energy-panel endpoint refinement agrees to
1.58e−8 relative. Two native momentum-cutoff steps agree with the
production derivative to 5.30e−6 and 5.37e−6 relative.
[Production and native comparisons](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/root-historical-averaged-integration/complete-review.json)

For the massless Ahrens neutral-current total with LocalFGM generation and a
same-radius Pauli veto, the uniform-volume vertex now also supports the
on-shell FermiMover option. Its energy is the nucleon energy at the sampled
momentum. The integration splits that momentum at the two transfer faces
where the recoil reaches the local Fermi surface. On the 1.2 GeV carbon-12
neutron profile, the fine native rate is 4.35644238786e-12 GeV^-2 per struck neutron.
Two signed native radius variations give 3.40655122e-13 GeV^-2 per struck neutron
per fm. The checked interface includes eleven active coordinates.

For constant generated removal, the FermiMover kinetic-binding option now
resolves the two collinear recoil-sphere boundaries in the incoming momentum
integral. At 1.2 GeV the C12 uniform-volume NC neutron profile gives
4.3085810492e-12 GeV^-2 per struck neutron. The native fine rule sampled
528 radii. Two signed steps give a removal-energy derivative of
−7.67018011e-13 GeV^-3 and a radius derivative of 3.61025600e-13 GeV^-2/fm.
Both agree with the checked twelve-coordinate matrix. The [native
stencils](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/local-pauli-kinetic-native-stencils-v1/summary.json)
record the full shifted means.

For the massless, same-local Pauli total with a density vertex, the generated
ground-remnant and on-shell calculations include the derivative of the accepted
radial measure. The upper support contributes the endpoint response minus the
normalized average. When the sampled rejection envelope clips the physical
density, its changing height also reweights the responses inside the plateau.
The linked comparisons cover the ordinary C12 profile, a shorter C12 radius
and a clipped Fe56 ground-remnant case. Rates in these comparisons are per
struck nucleon.

For constant generated removal under kinetic binding, the shorter C12 density
profile at 1.2 GeV gives 4.23804356e−12 GeV⁻² per struck neutron. Reweighting
the native radial responses on the same support gives a radius derivative
of +4.75649e−13 GeV⁻²/fm and a removal-energy derivative of
−7.41018e−13 GeV⁻³. A direct public JVP checks their combined response.
[Whole native differences](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/local-pauli-kinetic-density-native-v1/summary.json) · [Integrated directional check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/local-pauli-kinetic-density-live-v1/review.json)

For momentum-dependent FermiMover binding with a constant LocalFGM removal
energy, the replacement switch leaves the accepted state unchanged whenever
the resolved removal is nonnegative. GENIE clamps configured same-charge XML
values at zero. The fallback uses the target's actual Wapstra value. In the
C12 density-vertex example, the compiled Pauli total remains
4.23804356215×10⁻¹² GeV⁻² per struck neutron with replacement enabled.
The joint radius/removal derivative agrees with both linked differences.
[Native flag comparison and production directional derivative](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/local-pauli-constant-removal-mb/comparison.json)

For momentum-dependent LocalFGM removal with kinetic FermiMover binding, both
the signed removal and ForcePositive prescriptions have linked C12 results at
1.2 GeV. The table gives the massless Ahrens NC rate per struck neutron and
its two nuclear derivatives. Both vertex profiles have the same radial
endpoint. The uniform-volume case uses R0 = 1.4 fm and the density case uses
R0 = 1.4/3 fm under GENIE's three-radius convention.

| Vertex | Removal prescription | Rate (GeV⁻²) | ∂rate/∂R0 (GeV⁻²/fm) | ∂rate/∂removal (GeV⁻³) |
| --- | --- | ---: | ---: | ---: |
| Uniform volume | ForcePositive | 4.30686363e−12 | +3.74836955e−13 | −1.96393358e−13 |
| Uniform volume | Signed | 4.32343969e−12 | +3.52062357e−13 | −5.97174148e−13 |
| Density | ForcePositive | 4.23360349e−12 | +4.93893212e−13 | −8.43410259e−14 |
| Density | Signed | 4.25461006e−12 | +4.63926078e−13 | −5.46843203e−13 |

Both density profiles passed the twelve-coordinate checked operators. Direct
production JVPs with direction (+0.3, −0.7) reproduce the two native
differences in each case. [ForcePositive operator comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/local-pauli-correlated-density-operators-v2/positive-review.json) · [Signed operator comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/local-pauli-correlated-density-operators-v2/signed-review.json) · [Production JVPs](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/local-pauli-correlated-density-live-v1)

### Nonlocal generation with a local recoil veto

For a bound Bodek–Ritchie initial state, the generated Ahrens total can use a local Fermi momentum for the recoil veto. For each bound state the port averages the veto over the vertex law at the possible recoil momenta. The electron-mass-dependent Rosenbluth calculation has a separate qualification.

The following native comparisons use a 1.2 GeV neutrino on a carbon-12 neutron, ground-remnant binding and the same maximum physical radius for both vertex laws. Two independently displaced values of `NUCL-R0` give each central-difference stencil.

| Vertex | R0 (fm) | Rate per struck neutron (GeV⁻²) | ∂rate/∂R0 (GeV⁻²/fm) | Largest relative discrepancy across the two derivative stencils |
| --- | ---: | ---: | ---: | ---: |
| Uniform volume | 1.4 | 4.31867621810e−12 | +4.03651285936e−13 | 4.65e−8 |
| Nuclear density | 1.4/3 | 4.23464778797e−12 | +5.42081716644e−13 | 8.32e−9 |

The full density-vertex rate agrees with GENIE within 1.51e−9 relative. [Uniform-volume comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/root-nonlocal-pauli-R0-review.json) · [Density comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/root-nonlocal-density-reweight/complete-review.json)

In the EffectiveSF fold, both 1p1h and 2p2h hit-energy laws enter when their source weights are positive, including when `KeepHitNuclOnMassShell` is set. The transfer and momentum quadratures split where each active law reaches the recoil sphere. For SpectralFunc1d with momentum-dependent removal, those boundaries follow the removal spline on each accepted momentum interval. The carbon-12 comparison resolves 24 such crossings over six beam-energy and Fermi-momentum settings. [EffectiveSF threshold comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/nonlocal-effective-total-source/contacts.json) · [Benhar spline crossings](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/nonlocal-spectral-binding-faces/review.json)
