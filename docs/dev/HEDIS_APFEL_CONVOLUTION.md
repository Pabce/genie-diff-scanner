# APFEL massless coefficient construction

The [coefficient seal](../../audit/full-port-execution-2026-10-31/hedis/apfel-convolution-seal.json)
qualifies two bounded construction profiles. It does **not** qualify HEDIS NLO
structure functions, a cross section, massive FONLL/FFNS coefficients or a tune.
The five columns are C2q, C2g, CLq, CLg and C3q at order alpha_s/(4*pi).
Only the native internal first-row coefficients are represented; external grids
are a different contract.

| Profile | Construction | Qualified evidence |
|---|---|---|
| Continuous geometric coefficients | Exact geometric relation, integer cells in u=-log(y)/step, cubic endpoint map, 64-point Gauss rule per cell, double coefficients before storage | 1,810 values, four native five-point XGrid-Min derivative stencils, 32→64 value/gradient refinement and two isolated eager/JIT/JVP/VJP cases |
| Literal fresh-process SC storage | Native unsplit 8/16-point DGAUSS policy at tolerance1e-5, followed by each binary32 SC assignment | 35,328 stored scalars bit-identical to native, including six untouched terminal slots; two isolated eager/JIT cases |

The two XGrid-Min values are1.07e-6 and2.1e-5, with locked subgrid interval
counts (90,45,40) and (90,57,40). The live
[grid construction](HEDIS_APFEL_GRID.md) propagates XGrid-Min into each logarithmic
step and rejects changed topology. The nominal1e-6 snapping boundary is not a
qualified derivative profile. CF, TR and the pinned zeta2 literal remain native
constants, not invented XML fit coordinates.

The continuous profile's maximum scaled native value difference is3.593e-10.
Its value and derivative refinement differences are2.137e-9 and1.048e-10.
The native derivative maximum is3.442e-7 against the unchanged2e-6 gate; the
pure five-point stencil differs from AD by at most2.819e-10. Native comparison
uses the unchanged APFEL integrand with DGAUSS split at its interpolation knots
and tolerance1e-9. This explicitly differs from its original unsplit controller.
The continuous first-row kernel accepts a step and interval count, not arbitrary
knots that it would silently replace by a geometric grid.

The literal profile uses the pure [DGAUSS controller](../../src/genie_diff_scanner/numerics/apfel_dgauss.py)
and [native-policy convolution](../../src/genie_diff_scanner/models/apfel_zm_native_convolution.py).
A separate120-coefficient unrounded pilot matches native to5.122e-13. The
controller preserves its local 8/16 comparison and restart on the remaining
interval. Completion of this controller is not a rigorous accuracy bound.
Nonfinite rules, its minimum-interval failure and the explicit work cap return
invalid NaN with a reason; they cannot be interpreted as physical zero.

[SC packing](../../src/genie_diff_scanner/models/apfel_zm_storage.py) performs the binary32
assignment before widening for subsequent arithmetic. Its layout is
`[displacement,nf=3..6,gluon/PS/NS+/NS-,LO/NLO,F2/FL/F3]`. Both non-singlet
channels and all four flavor-count slots are independently checked. The
initializer computes displacements0..nin-1; the fresh process's untouched nin
slot was read back as zero. A previously mutated process is outside this
explicit `fresh_process_zero` policy.

No straight-through derivative is permitted through SC rounding. Both tangent
and adjoint operations on the narrowing primitive explicitly produce NaN.
The continuous profile has its own bounded derivative evidence; it is not the
derivative of the literal stored map. General raw-kernel gradients remain
unqualified outside the recorded domain and refinement checks.

Eleven focused tests cover closed-form logarithmic moments, cancellation of
identical plus/local terms, native quadrature control, invalid inputs and the
rounding derivative guard. Four isolated cases verify the supplied native
fixtures without GENIE, ROOT, APFEL, LHAPDF, subprocesses or reference-tree reads.
Their total compute times were6.30s for continuous values/JVP/VJP and8.64s for
literal values/rounding guards. These are bounded checks, not a full-observable
performance claim. The seal verifies28 distinct native outputs,86 loaded-image
path/UUID identities, source/build hashes and the saved failed attempts.

## Preserved numerical failures

The original unsplit native tolerance1e-9 comparison differed from the
converged cell rule by3.680e-5. Splitting the same native callback at the same
interpolation knots reduced the difference to3.593e-10. The original result is
retained and is reproduced by the separate native-policy path; it was not
replaced by the converged result under the same label.

A tighter split-native tolerance1e-11 produced NaN for two singular terms in
grid3, alpha1. That complete output is preserved. Subsequent qualification
uses the previously successful1e-9 setting, with unchanged comparison gates.

Direct knot/ratio evaluation produced finite-difference subtraction noise near
the plus endpoint. An initial log-coordinate version still lost precision in
`1-exp(-t)`. The final continuous profile uses `log(y)=-t`,
`1-y=-expm1(-t)`, exact integer-cell roots and a product-minus-one recurrence.
All earlier source snapshots, failed stencils and successful native vectors
remain available. Only identical reference vectors were reused; all final pure
values and derivatives were recomputed. No gate was relaxed.

Independent reviews cover the
[original formula and policy separation](../../audit/full-port-execution-2026-10-31/review-apfel-zm-convolution/source-review.json),
[geometric substitution](../../audit/full-port-execution-2026-10-31/review-apfel-zm-log-convolution/result.json),
[stable endpoint evaluation](../../audit/full-port-execution-2026-10-31/review-apfel-zm-log-convolution/stable-coefficients-supplement.json)
and [saved native results](../../audit/full-port-execution-2026-10-31/review-apfel-zm-results/result.json).
The [seal reproducer](../../audit/full-port-execution-2026-10-31/hedis/seal_apfel_convolution.py)
performs artifact verification only and took0.14s; it does not repeat science.

APFEL3.1.1 remains the pinned GPLv3 dependency identified in
[the primitive documentation](HEDIS_NLO_PRIMITIVES.md). Operator assembly,
PDF rotations, double structure-function convolution, component cutoffs and
HEDIS table/density composition still require their own qualification.
