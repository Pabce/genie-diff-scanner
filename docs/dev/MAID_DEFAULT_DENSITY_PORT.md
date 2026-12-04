# Ordinary Default MAID resonance density

[`maid_xsec.density`](../../src/genie_diff_scanner/models/maid_xsec.py) preserves the pinned
GENIE `MAIDRESPXSec` response, running width, support and Hand-flux formula.
The measure is d²σ/(dW dQ²), GeV⁻⁵ per hit nucleon. This certificate selects
ordinary `Default` proton/neutron helicity providers, MAIDW2, no RS fallback
and no native RS W cap. The native off-resonance longitudinal convention is
unchanged; physical, density-resonance and provider masses remain distinct.

The [bounded seal](../../audit/full-port-execution-2026-10-31/maid/default-density-seal-v1/seal.json)
verifies 480 native point values for free stationary p/n and all six charged
lepton signs/flavors. The maximum scaled density difference is `5.965e-15`.
This uses the actual `G21_11m_00_000` XML namespace, including its MAID
CommonParam. The earlier G21_11a construction failure is preserved: no XML
or registry completion was used to produce this accepted profile.

At the 56 recorded E=4 GeV electron interior states, the complete resolved
428-coordinate manifest has 380 regular coordinates and 48 excluded
virtual-provider availability boundaries. All 380 regular partials have two
native finite-difference steps: 760 comparisons, maximum scaled discrepancy
`1.6361e-5` under the unchanged `2e-5` gate. Of those columns, 134 are locally
zero on this grid; this is not a claim that the controls are globally inactive.
The excluded controls remain visible and have no qualified zero derivative.
Support and provider-availability flags agree at every accepted stencil.

Two isolated production checks use the whole 380-coordinate vector for
proton and neutron groups. They verify value, JIT, JVP and every VJP component
against the saved full Jacobian, without native libraries, processes or
reference-repository reads. Four focused tests pass. The seal independently
reconstructs each native difference from verified request/output bytes,
active XML precedence and loaded-image identities: 1,524 native vectors and
85,768 rows are retained in two immutable archives. The
[independent density source review](../../audit/full-port-execution-2026-10-31/review-maid-density/source-review.json)
includes the repaired nonfinite-response status propagation. The
[independent saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-density/default-results-v1/result.json)
checks all archived native vectors, all 760 stencils and both complete
380-component isolated VJPs without new scientific runs.

These are point-density receipts. They do not qualify moving Wcut integrals,
physical-mass or arbitrary kinematic derivatives, other ordinary/RS provider
configurations, outgoing projections, nuclear folds or tune dispatch. Separate
family receipts cover some of those profiles. Raw gradients remain unqualified
outside the selected regular coordinate neighborhoods. Missing providers retain
physical zero, while malformed inputs and nonfinite responses remain distinct.
