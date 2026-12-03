# Kovalenko quasielastic charm density

The pure `charm_kovalenko` kernel follows `KovalenkoQELCharmPXSec`, including
its threshold-only kinematic check, native valence `x*f` integral, moving lower
limit, fixed upper limit 0.999, PDF lookup scale and hit-species multiplicity.
It preserves the native QAG numerical prescription; this is not a convergence
certificate for the underlying PDF integral. Requests needing further native
subdivisions fail explicitly in the bounded implementation.

The [density seal](../../audit/full-port-execution-2026-10-31/charm-kovalenko/density-seal-v1/seal.json)
covers 24 C12 muon-neutrino CC states at E=20 GeV, with three charm baryons
and four Q² values in each of the GRV98LO and BYPDF profiles. Values are in
GeV⁻⁴ per dQ² for the selected hit species. Maximum native value discrepancy
is 9.14×10⁻¹⁶. All tested native PDF integrals used the first 31-point panel.

All six owning XML controls, and the four additional BYPDF controls where
selected, pass 32 two-step five-point native derivative checks. The maximum
scaled discrepancy is 2.92×10⁻¹¹ against the fixed 2×10⁻⁵ gate. Five focused
tests and two isolated eager/JIT/JVP/VJP proofs pass. The latter retain
componentwise check metrics and saved Jacobians, but not raw JVP/VJP arrays.

The [independent review](../../audit/full-port-execution-2026-10-31/review-charm-kovalenko/qualified-results-v1/result.json)
verified 131 retained native vectors, 1,572 rows, the XML and runtime identities,
all derivative arrays and both isolated receipts. The seal verifies 768 files.
The BYPDF fixture explicitly sets PDF-Q2min=0.91 GeV²; the earlier comparison
against an unoverridden native fallback is preserved as a failed diagnostic.
The completed GRV98 comparison and isolated proof were reused only after exact
source, input, value and Jacobian checks.

Other flavors and target domains, independent kinematic/mass derivatives,
finite Q² integrals, native totals, nuclear motion and full tune composition
remain separate work. Negative native responses are not qualified predictions.
