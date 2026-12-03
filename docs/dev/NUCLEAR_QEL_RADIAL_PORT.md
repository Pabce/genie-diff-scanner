# LocalFGM vertex-radius CCQE average: development status

**2026-11-15 correction:** the historical normalized-histogram API below rejects
empty outer histograms. A native sampler witness shows LocalFGM accepts a p=0
state there; blanket generated-law invalidity was incorrect. The separate
`nuclear_measure` accepted-state profile implements that source behavior.
[Heading 5 is reopened](PORT_HEADING_STATUS.md) pending full fold/derivative
qualification. Retained nonempty-profile evidence is unchanged.

The separate `models/nuclear_qel_radial.py` composes the live-shell
[joint nuclear measure](NUCLEAR_RADIAL_PORT.md) with the
[fixed-radius CCQE state average](NUCLEAR_QEL_LOCAL_PORT.md). The complete matched native radial value for the explicit fixture below
is accepted, with separate momentum, radial and complete angular value refinements. Joint finest-rule convergence,
gradient qualification, owning native Integral and full-tune closure remain open. Raw errors are unavailable (NaN),
and its generic gradient status remains unqualified even for a zero value.

The separate `models/nuclear_qel_radial_checked.py` adds an explicit two-rule
value comparison. Callers supply static coarse/fine `Rule` counts for radius,
momentum, orientation, angular transfer and azimuth. No refined count may
decrease, and at least one must increase. The returned `Comparison` retains
both raw results, including their unresolved probability and partial values.
Its difference is a numerical estimator, not a rigorous error bound. Invalid
inputs from either rule cannot become an accepted total. Successful value
refinement leaves gradient status unqualified, including at zero value; an
undefined-derivative flag from either rule is retained. This wrapper does not
select a qualified profile or establish which axes need further refinement.
Four focused wrapper tests pass using explicit synthetic raw results. They
check value convergence, invalid coarse measures, malformed tolerances,
undefined derivatives and the zero-value/nonzero-gradient case. They make no
nuclear cross-section evaluations.

The intended ordinary nuclear branch is an expectation over the normalized
vertex law and, at each radius, the native conditional momentum/removal and
isotropic direction measures. It includes physical zero cross sections.
Positive-removal retries condition the momentum law at the sampled radius;
their acceptance never reweights the radial law. An unavailable conditional
measure invalidates the total and contributes to the separately reported
unresolved radial probability. A partial integral remains diagnostic.

The radius limit, histogram-activation shells, positive-removal clipping
shells, conditional normalizations and all subsequent angular boundaries
remain live. Gaussian quadrature approximates the exact finite histogram
law. There is no fitted density, interpolation surrogate, smoothing or
acceptance normalization. Species multiplicity is already in the fixed-state
kernel and is not applied again.

## Resolved native fixture

The source/runtime-locked exporter in
`audit/full-port-execution-2026-10-31/nuclear-qel-radial/registry-v1/`
resolves a direct `LwlynSmithQELCCPXSec/Dipole` fixture after G21 bootstrap:

- `XSec-Integrator` is `NewQELXSec/Default`, with averaging enabled by the
  optional source default and 500 configured nucleon throws.
- `VertexGenAlg` is `VertexGenerator/Default`, density method 1, `NUCL-R0=1.4`.
  Its C12 vertex radius extends to 9.615599637447987 fm.
- `IntegralNuclearModel` is `NuclearModelMap/Default`; C12 resolves through
  `NuclearModel` to `LocalFGM/Default`.
- Binding is `UseNuclearModel`, and the nuclear-influence energy cutoff is
  10 GeV. The source uses the special zero-momentum branch only for energies
  strictly above this cutoff; it retains the removal energy from a generated
  nuclear state. That branch is separate from the ordinary radial fold.

The baseline selected child omits `SRC-Fraction` and `LFG-MomentumMax`, whose
source defaults are 0 and 1 GeV respectively. Momentum-dependent removal and
positive-removal conditioning are disabled; its C12 removal offset is .02 GeV.
The initial radial cross-section pilot deliberately uses the explicit
SRC=.2, pmax=1.0005 GeV, cutoff=.70037 GeV, removal=.0317 GeV,
momentum-dependent and positive-removal profile already used for the
fixed-radius slice. This is an XML override fixture, not a baseline tune claim.
The baseline's empty outer-radius histogram is invalid as a normalized PDF.
Its native accepted state is a p=0 atom, now handled by the shared accepted-state
profile. The legacy fixed-radius/owning calculation also uses this law, while
`measure_profile='native_public_probability'` retains the distinct normalized
histogram diagnostic. Its nonempty integration kernel is unchanged. Full
radial native/derivative and regression reclosure remains in progress; see the
correction above.

Native `VertexGenerator` samples `r² Density(r,A)` on `[0,3 R0 A^(1/3)]`.
For this C12 fixture, the native source-order envelope loop executes 121
floating-point steps; its independently located peak/envelope ratio is
.8333333373797518. The envelope therefore does not clip this fixture's radial
law. No general envelope assertion or sampler-equivalence claim follows.
Uniform-volume method 0 uses its separate `[0,R0 A^(1/3)]` law.

## Current checks and remaining qualification

Four inexpensive outer-measure tests pass. They compare uniform-volume and
C12 MHO density second moments, normalization and R0 derivatives with closed
forms. The density checks include both R0=.7 and 1.4 fm. They also prove
cancellation of artificial live pmax/removal-shell dependence, distinguish an
invalid conditional measure from a physical zero, and check malformed R0 values.
These tests use an independent polynomial integrand; they do not qualify the
nuclear cross section.

The independent [source review](../../audit/full-port-execution-2026-10-31/review-nuclear-qel-radial/REPORT.md)
found no new measure or invalid-status defect in the declared ordinary
LocalFGM expectation. It checked native sampling order, the retained
high-energy removal-energy draw and the fixture-specific vertex-envelope
qualification. Numerical cross-section and gradient acceptance remain separate.

The explicit C12 pilot has 391 nonempty radial shells within 3,999 allocated
slots. A bounded timing pilot evaluated six central, probability-quantile and
outer radii at each of two inner rules. All 12 conditional values were finite;
the largest coarse-to-fine relative change at those samples was 7.31e-6.
The measured conservative estimates for a two-node-per-shell radial pass are
9.70 seconds with momentum order 4 and 185.61 seconds with momentum order 16.
These are cost and selected-radius diagnostics, not radial convergence tests.
The pilot's first attempt
requested an unsupported one-node rule before any cross-section evaluation;
the preserved failure is followed by a fresh order-2 inventory in
`cost-pilot-v2`. The native registry output was reused unchanged.

An independent linked-native node exporter agrees with the pure
radial measure at orders 2, 4 and 8 across all 391 shells: up to 3,128 nodes,
maximum radius difference 1.30e-13 fm and weight difference 7.87e-15.
It locates density crossings by native
service calls and bisection, rather than using the pure analytic inverse.
This measure-only check makes no cross-section calls. The subsequent radial
cross-section pilots began after the fixed-radius dependency was sealed.
The native order-8 normalization and radius-squared moment agree with independent
closed forms within 5.24e-16 and 1.77e-15 relative. Their order-4-to-8 changes
are 1.69e-9 and 2.52e-9. These measure checks do not certify convergence of the
cross-section integrand.

A separate R0=.7 fm measure fixture has 349 nonempty shells and a substantial
upper-limit effect. Six linked-native node exports and pure orders 4/8 agree
with the independent C12 closed forms. Two native central-difference steps
give the normalization and normalized-radius-squared derivatives within
2.24e-7 and 2.02e-8 relative, respectively. The pure order-8 derivatives are
0.006711368648610399 and 1.4529329590345876 in their corresponding fm units.
The source-order rejection envelope remains above the analytic density peak
through both stencils (peak/envelope below .834), even though its floating
loop executes either 120 or 121 steps. This envelope check uses the independent
closed-form density and native loop order, without generating events. The
evidence is `r0-measure-v1`; no cross-section derivative is promoted by it.

The first full radial value pilot uses the qualified fixed-radius kernel with
a deliberately coarse inner rule: momentum order 4, orientation order 8,
transfer and azimuth orders 12. Radial orders 2, 4 and 8 give
`1.1946365239667912e-10`, `1.1946422564485827e-10` and
`1.1946422557295975e-10 GeV^-2` per nucleus. The successive relative changes
are 4.80e-6 and 6.02e-10, with no unresolved radial probability. This establishes
shell convergence for that inner rule only. It does not establish convergence
of the full integral. The cold evaluations took 9.47, 18.06 and 35.69 seconds.

The complete independently mapped linked-native coarse projection now covers
all 782 radial nodes at r2/p4/c8/q32/phi16. Native and pure results are
`1.1946363664822903e-10` and `1.194636349320614e-10 GeV^-2`, differing by
1.437e-8 relative; the largest node difference is 1.258e-7. It reuses the seven
original native-node checkpoints and keeps every physical-zero node. This is
a matched raw-rule comparison, not a converged native total. All native
requests, outputs, runtime images and node weights are retained in
`full-native-coarse-v1`.

At radial order4 (1,564 nodes), increasing the momentum/orientation/transfer/
azimuth rule gives `1.194638107559189e-10` at p8/c12/q24/phi16,
`1.194637081569469e-10` at p16/c16/q32/phi24, and
`1.1946367110058565e-10` at p32/c16/q32/phi24. The last momentum doubling
changes the total by 3.102e-7. It took 1,068 seconds of compute, saved in
16-node chunks. Selected-axis checks isolate momentum as the remaining
numerical sensitivity; those sampled radii do not replace a complete
refinement. A new p64 diagnostic uses the six largest current weighted-error
radii plus three probability quantiles. It reuses five prior p64 values and
computes four new ones; its largest p32→64 point change is 6.210e-8. The
[full r4/p64 pass](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/momentum64-full-v1/summary.json)
then completed, reusing all 13 available radius values. Its total
is `1.1946367463037654e-10`, a 2.955e-8 change from r4/p32. The separate r8/p64
continuation completed all 3,128 radial nodes in 196 bounded chunks, giving
`1.1946367455866345e-10`, a 6.003e-10 change from r4/p64. The chunks took
4,281 seconds of compute and retain the complete saved-node evidence. A
saved-only closure verifies all weights, nodes, identities and the total.
Selected c16→32, q32→64 and phi24→48 checks at 15 radii change conditional
values by at most 4.463e-12; they are sampled diagnostics, not a complete
multiaxis or gradient certificate. No final native or gradient acceptance is
implied by this pure value refinement.

The complete matched native radial comparison now passes, as recorded in the
[2026-11-02 independent acceptance](../../audit/continuous-campaign-2026-11-02/radial-review/acceptance.json).
All 1,564 nodes at r4/p32/c16/q32/phi24 were reconstructed from native momentum
partials and their weights. Native and pure matched totals are
`1.1946367108326796e-10` and `1.1946367110058555e-10` GeV^-2 per nucleus
(relative difference 1.45e-10; maximum per-radius difference 5.04e-10).
Native source selects 64 momentum nodes at 1,343 radii and 32 at 221 radii
where the Pauli join is zero; both branches are complete and normalized.
All 102 loaded-image identities and 6,911 source/artifact identities pass.
The completed native campaign records 4,188,455,256 density calls.

The [canonical archive](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/canonical-full-native-v1/manifest.json)
losslessly preserves 6,676 original files in 27,943,433 bytes, with no local
original deleted. The [restore helper](../../audit/continuous-campaign-2026-11-02/radial-review/restore.py)
verifies hashes and restores missing files with `--restore`, refusing divergence.
The original raw campaign summary keeps its historical unaccepted flag; this
separate reviewed receipt supplies the bounded acceptance.

Still required are joint finest-rule convergence,
other active nuclear XML derivatives and relative accuracy of the nominal R0=1.4 tail,
integrated FF-gradient refinement with a source-backed compositional bridge,
and physics validation of the checked acceptance API. The SF1d and MB replacement sampler-law issues,
other nuclear models, wider targets/flavors and complete tune dispatch remain
separate outstanding work.

The separate active-cutoff R0=.7 cross-section derivative now has a bounded
[independent boundary-reference acceptance](NUCLEAR_QEL_R0_BOUNDARY.md).
This preserves the nominal R0=1.4 fixture and its unresolved tiny-tail
relative derivative, and does not change generic gradient statuses.

The [complete nuclear QE angular value refinement](NUCLEAR_QEL_RADIAL_ANGULAR.md) is independently accepted over all1564 radii at fixed r4/p32. The orientation/transfer/azimuth rule doubles to32/64/48; the complete value changes by 1.16e-12 relative. Joint finest-rule convergence and integrated gradient/tune qualification remain separate.

The [bounded nuclear-control pilots](NUCLEAR_QEL_BOUNDED_CONTROLS.md) are complete: two full radial measure rules and five conditional derivative cases. The coarse r4 normalization derivative misses its gate, while r8 passes; complete folded nuclear gradients and moving-interface terms remain unqualified. Measured warm cost is 19.55 seconds per conditional radius.

The [nominal R0 continuous-boundary reference](NUCLEAR_QEL_R0_NOMINAL_REFERENCE.md) is independently accepted at 1.85e-7 relative to the native-derived composition. The literal finite-rule r4/r8 AD limitations remain, both one-ulp geometry conventions are explicit, and no production derivative or full-tune qualification changed.

The [complete nuclear QE FF derivative anchor](NUCLEAR_QEL_FF_ANCHOR.md) now covers all 42 coordinates and 1564 radii. Independent sum and analytic-prefactor checks pass; ten momentum/angular pilot points also pass their diagnostic gates. Full folded derivative refinement, nuclear-control transport and tune qualification remain open.
