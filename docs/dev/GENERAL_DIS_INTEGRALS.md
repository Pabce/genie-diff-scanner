# DIS finite-bin integrals

`models.dis_integrals` implements deterministic integrals of the direct QPM and
Aivazis xy densities. Only the two CC bins below currently have reviewed native
and derivative evidence. General totals, outgoing-lepton projections and other
flavor/target/bin combinations remain under validation.

The integration uses Q² then x, with the exact xy Jacobian `1/(2 M E x)`.
It intersects W, Q², x and y bounds with native massive-lepton support. PDF-grid
triangles, BY scaling inverses, slow-charm thresholds, consumer floors and
physical-bin boundary crossings stay live under differentiation. The stored
Q² uses the off-shell hit mass; the internal charm Q² uses the separate PDG mass.
No event-sampling or fitted normalization is introduced.

The [second pilot](../../audit/full-port-execution-2026-10-31/dis-general/integrals-pilot-v2/summary.json)
checks C12 CC bins at E=20 GeV, Q² in [0.85,1.15] GeV² and x in [0.03,0.2].
The charm integral is 2.2397676425e-12 GeV^-2 and the QPM integral is
4.8260114236e-11 GeV^-2. Order-4 to order-6 value changes are 7.42e-9 and
9.77e-11 relative. Scaled derivative changes are at most 1.36e-5 and 2.61e-7,
respectively, against a declared 5e-5 refinement gate. Numerical refinement is
an empirical acceptance check, not a rigorous error bound.

Every active quadrature node is compared to native GENIE. All three charm
coordinates and seven selected QPM coordinates have two-step native finite
differences, with moving nodes recomputed for each perturbation. The largest
scaled discrepancies are 1.46e-8 and 6.74e-10. This is not qualification of every
QPM integral coordinate. The first pilot's insufficient refinement is retained;
adding physical-boundary crossings resolved the demonstrated omission.

[Independent review](../../audit/full-port-execution-2026-10-31/review-dis-integrals/REVIEW.md)
derives the Jacobian, allowed-W envelope, fixed-x/fixed-y angular crossings and
BY/Aivazis inverses. Independent inverse/root residual checks and exact source
identities are recorded in its seal. Four focused tests cover these helpers,
a constant-density Jacobian integral and zero/reversed bounds.

Large raw attempt files are losslessly compressed, with original and archive
hashes plus round-trip verification in the
[archive manifest](../../audit/full-port-execution-2026-10-31/dis-general/raw-archive.json).
Immutable normalized native cache receipts are unchanged and remain reusable.

GENIE's `DISXSec::Integral` is a separate contract: its fresh path forces
no-nuclear-correction and skip-process bits, and its default integrator is
adaptive. Its cached spline and existing spline-list branches are also distinct.
The direct-density finite-bin evidence here does not qualify those totals.

The low-level node builder also accepts explicit outer Q² splits for separately
qualified projections. The [second source bridge](../../audit/full-port-execution-2026-10-31/dis-general/integral-geometry-bridge-v2/summary.json)
checks that the existing direct-bin values and all30 represented derivative
columns remain bit-identical with the default geometry; eight focused tests
pass. This optional input does not promote the developing fresh-total integral.
