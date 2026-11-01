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

The form-factor profile is BBA07/Dipole, reusing the independent pure LS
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

The [3D value pilot](../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/pilot-v2/summary.json)
passes 24 native comparisons, including scale and CKM overrides, with maximum
relative error 6.853e-16. Its
[43-coordinate campaign](../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/xml-v1/summary.json)
checks all 42 BBA07/Dipole/model XML coordinates plus the selected removal
offset with two independent native finite-difference steps: 86 checks, maximum
scaled error 1.018e-8. The 3D scale derivative is exactly zero.

The [native96 projection pilot](../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/projection-pilot-v1/summary.json)
passes 24 comparisons within 1.952e-15. The 96→192 refinement changes values
by at most 4.882e-16 and all 43 scaled gradients by 1.036e-15. The separate
[native projected-XML campaign](../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/projection-xml-v1/summary.json)
passes all 43 coordinates at two steps: 86 checks, maximum scaled error
1.018e-8. The projected scale derivative is active and linear.

The [utility/target pilot](../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/utility-pilot-v1/summary.json)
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
[3D contraction](../audit/full-port-execution-2026-10-31/review-nuclear-smith-moniz/source-review.json)
[moving momentum projection](../audit/full-port-execution-2026-10-31/review-nuclear-smith-moniz-projection/result.json),
and [actual utility resolution](../audit/full-port-execution-2026-10-31/review-nuclear-smith-moniz-utility/result.json).
The [resume guard bridge](../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/namespace-guard-v1/seal.json)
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

The declared nuclear domain requires A>=4, regular positive momentum and
Q², nonnegative transfer/binding, positive kF and finite positive flux. Zero
momentum, singular lepton/flux endpoints, exact competing bounds and
occupation/angle joins do not acquire ordinary derivative qualification.
Raw APIs report errors as NaN and gradients as UNQUALIFIED (or the stronger
UNDEFINED_DERIVATIVE at explicit joins). Receipt acceptance is limited to
its exact source, parameters and domain; it is not a runtime convergence test.

The remaining work is the fixed-Q² transfer interval with actual residual
mass, Q² overlap roots, the threshold/minimization contract and independently
refined full totals. Native one-dimensional `XSec` is its separate stationary
branch, not the RFG transfer integral; no alias substitutes one for the other.
The A<4 branch, its radiative/Pauli factors and full nuclear response also
remain separate. The exact source-backed next steps are retained in the
[phase contract](../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/phase-contract-v1/PLAN.md).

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
