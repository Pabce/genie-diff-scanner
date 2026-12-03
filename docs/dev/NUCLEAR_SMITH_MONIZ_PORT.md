# Smith–Moniz nuclear CCQE: bounded densities and utility inputs

`models/nuclear_smith_moniz.py` implements the pinned native interior density
`d3sQES_dQ2dvdkF_SM`, with measure d³sigma/(dQ² dnu dp) in GeV^-6.
`models/nuclear_smith_moniz_projection.py` supplies the live utility values,
native momentum interval, and fixed96 Gaussian momentum projection with
measure d²sigma/(dQ² dnu) in GeV^-5 per nucleus. These are explicit direct
SmithMonizQELCCPXSec/Dipole and SmithMonizUtils profiles, bootstrapped using
G21 configuration; they do not close an entire tune or the full Smith–Moniz
total. The owning source is GENIE
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`,
`Physics/QuasiElastic/XSection/{SmithMonizQELCCPXSec,SmithMonizUtils}.cxx`,
by Igor Kakorin and the GENIE Collaboration, adapted from the Kuzmin,
Lyubushkin and Naumov implementation.

The original reference profile uses BBA07/Dipole, reusing the independent pure LS
provider. Form factors retain the physical initial nucleon mass; the native
W1–W5/T1–T5 contraction uses its distinct fixed mean mass. CKM-Vud is live.
The 3D density deliberately omits QEL-CC-XSecScale and species count. Both
appear once, after the momentum projection. Native overrides prove the 3D
scale inactive and the projected scale linear. The GF, pion/W masses and
final-occupation temperature are explicit low-level inputs; they are fixed
internal constants in this native profile, not invented active XML controls.

The initial occupation is a sharp Fermi sphere with p<=kF. The final
occupation preserves the literal native 1−rho Fermi–Dirac expression with
T=.01 GeV, including its arithmetic behavior. This is not the LocalFGM
histogram law. The analytic azimuth/flux measure and distinct target,
initial/final nucleon and lepton masses follow the source directly.

The portable utility accepts the actual inherited canonical XML registry
and named table data. It uses exact-PDG then closest-Z Fermi-table lookup,
with the native sorted-PDG tie selection. Parameterized kF includes its
species factor, and is selected only for A>=6. The removal map sorts inherited
canonical keys, keeps the first insertion per Z, and clamps that selected
value to zero. Missing removal entries use the native semi-empirical formula;
A>=6 parametrized mode uses its separate binding parametrization. A<6 keeps
the table/map branch even when parametrization is requested. Unrestricted
malformed or noncanonical registry-key parsing is outside this input contract.

The first value/derivative fixtures are C12 ν/anti-ν of all three flavors at
E=8, Q²=.5, nu=.3 and p=.13, plus νmu at E=.8, Q²=.1, nu=.08, p=.1 and an
initial-occupation zero at p=.4. The table is Default with native resolved
kF=.221 and removal=.025. The source's 96-node projection integrates over
its live interval, including the angular lower limit and the initial-mass
occupation floor. When lower>kF, native collapses both limits to their
midpoint; the implementation keeps the native child evaluations and never
hides invalid arithmetic by multiplying it by a zero width.

The [3D value pilot](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/pilot-v2/summary.json)
passes 24 native comparisons, including scale and CKM overrides, with maximum
relative error 6.853e-16. Its
[43-coordinate campaign](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/xml-v1/summary.json)
checks all 42 BBA07/Dipole/model XML coordinates plus the selected removal
offset with two independent native finite-difference steps: 86 checks, maximum
scaled error 1.018e-8. The 3D scale derivative is exactly zero.

The [native96 projection pilot](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/projection-pilot-v1/summary.json)
passes 24 comparisons within 1.952e-15. The 96→192 refinement changes values
by at most 4.882e-16 and all 43 scaled gradients by 1.036e-15. The separate
[native projected-XML campaign](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/projection-xml-v1/summary.json)
passes all 43 coordinates at two steps: 86 checks, maximum scaled error
1.018e-8. The projected scale derivative is active and linear.

The [utility/target pilot](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/utility-pilot-v1/summary.json)
passes 84 native values over He4, C12, C13, O16, Ar40, Fe56 and Pb208, both
CC species, Default/SuSA tables, both parametrization settings, the same-Z
negative-removal clamp/alias, and two explicitly changed C12 table cells.
Maximum relative error is 7.719e-16. The observer exports and the validator
asserts the actual selected table entries, kF and removal energy. These
fixtures do not qualify all table-cell derivatives or arbitrary target XML
gradients. Its narrow development-only table-member access changes only
that observer process; GENIE source, object layout and runtime libraries
remain unchanged.

Native-free eager/JIT/JVP/VJP checks pass eight points and 43 coordinates for
both densities, in 3.16 and 4.39 seconds. Seven analytic/domain/fixture tests
pass. Independent source reviews are recorded for the
[3D contraction](../../audit/full-port-execution-2026-10-31/review-nuclear-smith-moniz/source-review.json)
[moving momentum projection](../../audit/full-port-execution-2026-10-31/review-nuclear-smith-moniz-projection/result.json),
and [actual utility resolution](../../audit/full-port-execution-2026-10-31/review-nuclear-smith-moniz-utility/result.json).
The [resume guard bridge](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/namespace-guard-v1/seal.json)
closes that review's namespace gap: added or removed XML candidates are
rejected before reuse. All 498 current configuration XML candidates match
the preserved identities. Five processor-only changes are bridged with
verified before/after snapshots and identical numerical processing ASTs;
models, native adapters and completed scientific outputs are unchanged.
The initial import failure was a Measure metadata label; its repair leaves
all numerical function/class ASTs unchanged. The first constant-integrand
test exposed a 6.13e-14 eager/JIT lower-endpoint cancellation difference;
the existing independently checked 2e-13 endpoint allowance is propagated
through its species/scale factor. Both original failures are preserved.

For A≥4 the direct nuclear density accepts finite nonnegative struck momentum
and Q², positive kF, and signed energy transfer. At zero momentum the linked
GENIE angular tests can return either a physical zero or a nonfinite result.
The portable operator preserves that distinction, including at adjacent
representable Q² values. The native96 projection can have a collapsed finite
momentum interval when the angular denominator becomes negative. An infinite
native endpoint gives an unqualified value. The compiled checks cover
[648 direct points](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-kinematics-production/compiled-3d.json)
and [423 projected points](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-kinematics-production/compiled-2d.json).
For the exothermic hydrogen-4 electron-neutrino case, the direct response at
Q²=0 and negative transfer can be positive. The corresponding native
momentum interval collapses and the projected rate is zero.
Raw kernels retain their derivative-status and error declarations. The
checked interface applies its own coordinate and numerical qualification.

The native one-dimensional `XSec` has its own hit-rest density and
kinematic limits. The limits use the struck four-vector's invariant mass,
the contraction uses the struck species' PDG mass, and RunningMA uses lab
energy for A>2. The [linked heavy hit-rest comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-hit-rest-native-v1/summary.json)
covers C12 moving and off-shell struck states, both sides of the public
Q² support, and toggle checks for the assume-free bit. It agrees within
9.55e-16 scaled across 36 points. The heavy owning total integrates the
RFG Q²/transfer projection. The A<4 owner integrates its one-dimensional
response with the native light-ion Pauli and free electron-flavor radiative
factors. The [current acceptance matrix](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/ACCEPTANCE_MATRIX.md)
links the threshold, projection and total results and tracks remaining
coverage.

The occupation derivative now uses an exact-primal numerical representation:
`1 - 1/(1 + exp(x))` retains the native forward arithmetic, while its analytic
JVP uses `exp(-abs(x))/(1 + exp(-abs(x)))**2`. The former automatic derivative
became nonfinite after `exp(x)` overflowed at high transfer even though the
native occupation stayed finite at one. No occupation law, temperature or
boundary changed. `occupation-ad-bridge-v2/result.json` proves expanded-primal
AST identity against the archived source, bit-identical values and all 43
projected partials, and unchanged finite-bin values with all 48 partials agreeing
within 1.362e-17 scaled. Four tests include an independent Decimal derivative,
JVP and VJP at ordinary and overflow exponents. Earlier native seals retain their
original identities; this explicit source bridge carries their bounded evidence
to the new helper. Full-total derivatives remain a separate qualification.

### Exact geometry contacts

The regular heavy owner reports a physical zero at the opening energy and
excludes it from checked differentiation. Below a strictly separated, regular opening
the zero has a zero derivative. The threshold utility also marks equality of
the nuclear and bound analytic candidates and their active CM contacts. A
corrected threshold requires a bracket below 50 GeV and uses the implicit
root of the minimum transfer gap. The simple-root derivative keeps the live
CM endpoint term `gap_q * dq/dparameter` when the minimizer is at an
endpoint. This covers the independently witnessed He4 lower-endpoint and
C12/Pb208 upper-endpoint contacts. An exact interior-to-endpoint transition
has `gap_q = 0`, so the two formulas for the first derivative of the minimum
agree when the energy root remains simple.

For a supported rate the heavy owner carries outer root tangencies, coincident
active roots, active transfer-domain contacts, and coincidences of requested
Q² bin edges with the native Q² limits into the gradient status. Inactive
zero-width quadrature panels contribute no rate or tangent. The compiled
interface guards the selected removal clamp and scale boundary separately.
These exact-contact exclusions apply to checked derivatives. The forward
value still uses the same source inequalities and clipped measures.


A [standalone replay](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-standalone-v1/summary.json)
checks the public point and total, Jacobian, JVP and VJP for Dipole, ZExp
and RunningMA against both native steps for every selected 42, 47 and 43
XML coordinate. The [source bridge](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-light-current-bridge-v1.json)
preserves those receipts through the shared optional validation hook.
The optional [BBA03](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-grouped-light-v1/BBA03-pilot/summary.json)
and [MK/Galster](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-grouped-light-v1/MKGalster-pilot/summary.json)
pilots compare two linked shape columns each in the point and owning
integral. BBA03's Q² join is inside the allowed interval and moves in both
the recalculated native integral and the portable rule. Full grouped
checked support remains open.


A heavy-target total uses its threshold to decide whether the incident energy
opens the channel. A tie internal to the threshold calculation affects the
total's derivative status at the opening itself. At a different incident
energy, the opening predicate is locally constant. The transfer limits and
other active contacts still set the corresponding status.


The compiled heavy branch also supports BBA03, Dipole/MK with Galster,
ZExp and RunningMA. The C12 lab and physical Q² bins reproduce linked GENIE
under simultaneous displacements of 30, 10, 49 and 45 active XML inputs
respectively. The checks include the moving BBA03 switch and the resolved
Dipole/MK registry. [Provider comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-provider-bin-contracts/mixed-directions/combined-review.json).
