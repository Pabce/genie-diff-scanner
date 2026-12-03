# General nuclear NewQEL integration

This is work in progress under original heading 6. It does not close that
heading or qualify a complete tune. See the [campaign contract](HEADING_CLOSURE_6_7_8.md)
and [working evidence](../../audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/PROGRESS.md).

`models/nuclear_measure.py` provides the source-specific accepted state measures
for BR, LocalFGM, EffectiveSF, SpectralFunc and SpectralFunc1d. Its state rules
retain momentum/removal correlation and conditional normalization. EffectiveSF's
FermiMover channel law is separate from the constant removal consumed by NewQEL.
Physical zero states retain their probability in the total. Invalid positive
measure is not discarded. The SF1d sampler compatibility profile integrates
its clipped acceptance law; it is explicitly distinct from public `Prob` and
does not imply event-sampler equivalence or repair finite-retry failures.

For nominal SRC=0, a finite histogram with no occupied bins gives an accepted
zero-momentum draw. A smaller positive local Fermi momentum can make GENIE's
first-bin coefficient overflow. In the pinned binary64 runtime the first
finite input is `0x1.250bfe1b082f6p-341` GeV. The linked histogram and draw
were checked at 65 neighboring inputs across that transition. In SF1d the
scanned rejection ceiling clips up to 3.78 parts per million of the public
probability integral across the 26 C12 and Fe56 configurations tested. In
SF2D the linear interpolation on every triangle stays below the rejection
ceiling. The probability of exhausting 1001 proposals is about 0.00577 for
C12 and 0.000775 for Fe56. The owning integrator's handling of that outcome
affects the finite-history prediction. [Independent sampler-law review](../../audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/root-original-item-6-4-review.json)

`models/nuclear_qel_general.py` implements the NewQEL held-state, fixed-radius
and owning nuclear expectation. It preserves the binding mode, boosts, species
factor, Pauli provider, vertex law and strict above-cutoff momentum assignment.
Above the cutoff the generated removal distribution remains active after
momentum is set to zero. The generic raw rule and paired value check retain
unqualified gradients. Source-supported exact spectral marginals are used only
when the response ignores the marginalized variable.

The portable `core/nuclear_input.py` resolver reads explicit resolved native
registries and hash-verified asset bytes before tracing. It separates actual
isotope map selection, integral empty-target model type, global empty-target
model type and the independently configured Pauli table. Fresh immutable maps
match fresh native configurations; they do not reproduce obsolete refinements
retained by reconfiguring a native map object. Optional `GetParamDef` leaves
remain coordinates, and native removal clamps preserve the original XML value.
Declared Fermi-table cell bindings are rebuilt live; named table/species aliases
are explicit. Consumers classify active and inactive fields.

`core/nuclear_qel.py` adds `new_qel_nuclear_expectation` to `compile_model`.
Its illustrative manifest (not in this repository) is a named BR
override fixture under qualification, not a stock G21 tune. Asset paths resolve
against an explicit `asset_root`. Values are in GeV^-2 per nucleus for the
requested hit species. A complete inclusive result still requires all channels.
The adapter uses grouped elastic/axial/current/TE providers, exposes all selected
continuous nuclear and Fermi-table XML leaves, and rejects inactive derivative
requests. Checked Jacobian/JVP/VJP operations require valid converged values,
open support/topology domains and separate derivative refinement. Raw value
convergence is never used as a substitute for derivative convergence.

The numerical options are explicit. Response-split momentum rules preserve the
original histogram bin mass and normalization. For constant-removal LocalFGM
without active MB replacement, the general response partition also resolves
the recoil/Pauli join and certified forward contact. It retains the finite-empty
accepted atom separately. Independent integral-model and Pauli selectors still
control the state; the numerical partition does not replace either service.
Gaussian vertex rules compress
the accepted continuous vertex measure with live moments. LocalFGM continues to
use its explicit moving radial shells. Fixed-support inactive histogram bins
use bounded recurrence coordinates to avoid spurious `0*inf` tangents; response
split/bin coincidences remain derivative boundaries. For an unclipped vertex
law, radial quadrature uses the continuous Leibniz boundary/normalization
derivative, as in the retained LocalFGM implementation. The optional Pauli CDF
already integrates that continuous law, so its live R0 derivative is retained
inside the outgoing-state response. This avoids subtracting a separately
integrated endpoint with unrelated quadrature error. Clipped-envelope
dependence remains live. Partial derivative kernels are checkpointable slices of one normalized
rule, and every slice is required in their sum.

For long calculations, `model.with_piece_executor(execute)` retains the same
public `evaluate`, `jacobian`, `jvp` and `vjp` methods while allowing a caller
to checkpoint individual numerical pieces. The callback receives a local
`(kind, rule, index, count)` ID, the actual kernel, parameters and points. It
executes that kernel or reuses a result with matching source, manifest, assets,
selected coordinates, parameter values, points and runtime identity. Piece
IDs alone are not cache keys. The library collects every required piece,
reduces in increasing index order, and applies its ordinary support and
separate value/derivative gates. Reduction roundoff can differ from an
unsliced call. The executor cannot supply final products or acceptance gates;
failed or missing pieces must remain failures. This optional host execution
path is under qualification alongside the default unsliced interface.

Native-invalid domains remain explicit. The full two-dimensional spectral
UseNuclearModel measure includes a positive-probability spacelike region. SF1d
with correlated removal and no RFG cutoff also contains supported spacelike
states; the default cutoff and constant-removal branches are separate cases.
Native process abort witnesses are retained. SF1d cubic bounds provide a
monotonic full-support certificate; an unproved certificate is unsupported,
not an accepted zero. BR/EffectiveSF and independent-removal spectral modes
also check the entire positive momentum support. A Gaussian rule can miss an
invalid tail between its last node and the native bin edge. Widened BR and
EffectiveSF native controls have such tails and abort in the native rest-frame
Q2-limit calculation; narrow controls remain valid. Above NewQEL's cutoff,
the source overwrites momentum before binding, so this generated-momentum
guard does not incorrectly reject that separate state law.

The averaged deterministic LocalFGM routes also certify their complete radial
support before evaluating the quadrature. A positive spacelike interval is
invalid even if every sampled node is timelike. An unavailable certificate is
reported as unsupported, rather than being interpreted as proof of a native
failure. These checks do not replace the separate momentum-reset branch. Ground-remnant
and Valencia checks use the full accepted momentum support, including
ForcePositive conditioning. Valencia uses the held local Fermi momentum for
a fixed-radius call and the complete radial Fermi range for an owning call.
For asymmetric species with a moving positive-removal cap, the certificate
includes its exact contact with each occupied histogram-bin edge. Analytic
slope bounds establish when those contacts and the two Fermi endpoints contain
the true maximum. Safe enclosing bounds and proved invalid intervals remain
valid certificates; genuinely unresolved bounds retain explicit unsupported
status. A finite-empty p=0 atom at a held-radius lightcone is invalid support,
whereas an isolated endpoint of a continuous distribution has zero measure.
For SF2D, an ordinary invalid-support result proved from immutable assets and
fixed masses is specialized before tracing; this avoids compiling an unused
joint rule while preserving the valid above-cutoff removal marginal.

Stock SRC=0 LocalFGM has a finite empty outer-radius public histogram, but the
source sampler accepts a p=0 atom there. The explicitly named accepted-state
profile now preserves that atom and its removal law in both the general and
legacy LocalFGM owning consumers. Public histogram APIs
still reject a normalized-density request. This corrects the former blanket
invalidity claim and reopens heading 5; full atom-fold qualification is pending.
The accepted-atom predicate uses the linked binary64 first-bin boundary
described above. The generic density, Pauli and vertex-CDF services retain
their separate exact zero-tail semantics.

Current evidence includes independent native fixed-radius BR/EffectiveSF and
SF1d folds, valid SF2D binding/cutoff branches, portable resolver tests, and a
saved native held-state adapter bridge with selected two-step FD/JVP/VJP tests.
Full owning-fold XML refinements, complete consumer/configuration coverage,
isolated averaged-model runtime qualification, retained regression bridges and
independent full-heading review remain required. The exact receipts and any
failed attempts are linked in the working evidence; no blanket acceptance is
implied by this interface documentation.

The resolved LocalFGM configuration also retains GENIE's load-time constraint:
positive `SRC-Fraction` requires positive `SRC-Ermv-sigma`, including when
replacement sampling is disabled. Public compiled calls check this for every
supplied XML coordinate before evaluating values or operators. It is distinct
from the state-support checks for a replacement branch that actually executes.
The MB proposal itself is generated before either binding or the above-cutoff
momentum reset. A positive-probability negative-original-removal branch above
`p = M_A/2` makes its square root nonreal and is rejected on every binding path.
The finite reversed proposal interval below that threshold is a separate real
sampling law; an alternate binding is not rejected merely for using it.

Two-dimensional spectral marginals can optionally be partitioned at response
boundaries. Every piece integrates the original triangular asset's quadratic
marginal, with one normalization across the full source support. This changes
the quadrature only. The default global rule is retained. Moving endpoints,
coalescing pieces and grid-knot contacts require their own AD checks; alternate
owning-fold qualification is still in progress.

EffectiveSF additionally has an opt-in numerical selector
`effective_quadrature: positive_components`. It constructs Gaussian rules for
the native s, shell and tail histogram submeasures, with the original common
normalization. The coefficients remain live mixture weights; their changes do
not move the component abscissae. This mode requires three positive nonempty
components. The default `combined` mode retains other valid coefficient sets.
The C12 conditional UseNuclearModel profile has now passed all 54 active
column refinements, native two-step checks for all ten nuclear coordinates,
and checked public operators. Its scoped receipts and independent review are
in `audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/`.
This does not extend its acceptance to other consumer profiles or relax any
derivative acceptance gate.

The opt-in `angular_quadrature: lab_transfer` evaluates the isotropic initial
orientation average in outgoing-lepton energy and transfer magnitude. Its
three-angle initial ring average is analytic for the smooth LS tensor. The
checked public route accepts BBA07 with the named Dipole, RunningMA and ZExp
axial models with transverse enhancement disabled. ZExp requires the
resolved axial coefficient count and high-Q² constraint flag. It preserves the original state weights, binding,
transfer cuts and optional independent Pauli CDF. The rule's `angular` and
`azimuth` orders control the two transfer coordinates; `orientation` is unused
on moving states. The stationary/cutoff branch retains its existing kernel,
so manifests must increase `angular` in the fine rule as well. Modest rules
use a whole-rule checkpoint; large conditional grouped state rules use up to16 momentum
columns per checkpoint to limit reverse-pass memory. Raw derivatives remain unqualified; the public
checked value/column gates and native qualification still apply. The default
`invariants` chart is unchanged. Linked fixed-momentum and complete selected
Valencia evidence is recorded in the heading-6 campaign. The EffectiveSF c3
column passes for the positive-component transfer rule above. Broader
owning configurations retain their own coverage gates.

For momentum-dependent LocalFGM with ForcePositive removal and Valencia
binding, `momentum_partition: response` splits the accepted momentum
histogram at the Pauli contact and any certified forward-recoil contact.
The split uses the original conditioned weights and the exact finite-empty
atom. The linked Ar40 charged-current witness qualifies the whole below-cutoff
rate for the explicit correlated 4 fm profile. Its above-cutoff momentum reset
has a separate native comparison.

The optional `pauli_cdf` vertex policy is under qualification. For a
radius-independent generated state/binding with a local Pauli veto, it uses
the exact accepted radial probability of satisfying that veto inside the
angular integral. LocalFGM generated states cannot use this reduction. MHO
and uniform-volume masses are analytic; Woods-Saxon still requires numerical
refinement. A new azimuth order belongs to the numerical rule, not the XML
physics tree. The original explicit-radius policies remain available.
Invalid vertex laws or active CDF moments retain invalid status, including
when the physical cross section would otherwise vanish. Recoil-species
queries remain separate from generated initial targets: the local service
returns zero for an absent recoil species, while a table service still reads
its configured cell. An independent full-support review and the ordinary
value/derivative refinement gates remain necessary for this developing path.

The optional `sampling_policy=finite_native_estimator` selector applies to
averaged SF1d and SF2D. It requires a positive integer `num_nucleon_throws` and an explicit
`prior_nuclear_state` with `momentum: [px, py, pz]` and `removal`. Its expectation
retains that state after the native 1001-proposal rejection limit, with the
subsequent successful-state mixture and the above-cutoff momentum-only reset.
The prior belongs to the selected spectral child. For a NuclearModelMap, its
above-cutoff copy/reset does not reset the child's internal momentum. No prior
state is inferred. The default remains `accepted_conditional_success`.
Both expectations use the accepted vertex law. Native vertex-generation
exhaustion throws instead of returning a rate, so the finite-history mean is
conditional on the call completing; aborted calls are never assigned zero.
Above the influence cutoff no vertex is drawn.
The raw finite-history response and derivatives remain unqualified; numerical
checked-operator convergence does not establish native finite-history closure.
The [targeted finite-history readback](../../audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/sf1d-finite-mean-v2/readback.json)
now verifies explicit ordinary and above-cutoff fixtures with nonzero proposal
acceptance, two native cutoff/Ma derivative steps and isolated checked operators.
The earlier unsplit native above-cutoff discrepancy remains recorded separately
from the support-split linked reference. These fixture results do not qualify
every SF1d configuration or a complete tune.

The [finite SF2D readback](../../audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/sf2d-finite-owner-v1/readback.json)
covers the ordinary OnShell and above-cutoff C12 owners with the explicit prior.
It qualifies 43 and 42 checked columns, respectively, with native mean
comparisons and two independent axial-mass steps for each case. The other
columns use paired portable refinements.

An unprovided target has different native behavior: SF2D outside exact C12/Fe56
and SF1d outside charge 6/26 reset both state fields before returning false.
The resolved `native_missing_target_reset` flag records this deterministic
failure. Owners that ignore the bool consume its unit p=w=0 state; public
`Prob` is zero and cannot define a normalized spectral shape. This path does
not substitute a neighboring spectral asset. Missing or corrupt bytes for
a target with a defined asset remain input failures. A fresh-response mixture
coefficient of one on the reset path is not a claim of sampler success.
