# Rein diffraction with current-state kinematics

The new `diffractive_rein` point profile implements `ReinDFRPXSec/Default`
for a stationary on-shell free H1 proton, weak CC/NC, in the struck-proton rest
frame. Its value is d³σ/dx dy d|t| in GeV⁻⁴ per proton. It is an explicit
current-state contract, separate from the [native history defect](DIFFRACTIVE_NATIVE_STATE.md).
The default history-dependent `DFRXSec` integral is not qualified.

The native adapter compares fresh interactions with states explicitly updated
through `UpdateWQ2FromXY` before native `XSec`. Both give bit-identical values in
192 tested states spanning six neutrino/antineutrino flavors, CC/NC and eight
kinematic choices. Pure values agree within 6.94e-16 scaled. Both finite-difference
steps for `DFR-Ma`, `DFR-Beta` and the phase-service `DFR-t-max` pass across 50
positive interior outputs, with maximum scaled error 1.95e-10. The interior
phase-cut derivative is locally zero; that is not a total/boundary qualification.
Six focused tests and isolated value/JVP/VJP execution over those 50 positive
outputs also pass. A zero-energy safe-input guard repair preserves all 192
accepted values and every XML derivative bit-for-bit; its initial failed test
is retained. The [point-only seal](../../audit/full-port-execution-2026-10-31/diffractive/point-seal-v1/seal.json) binds this evidence.
See [point evidence](../../audit/full-port-execution-2026-10-31/diffractive/points-v1/summary.json).

The point guard uses native threshold, W/Q² limits and t≥tmin, with the native
CommonParam[Diffractive] upper t bound. It does not add the `DFRXSec` integration
rectangle to point support. A separate consumer reads the integrator's t maximum;
future total operators must expose that dependence or an explicitly shared XML
binding. Equal independent hard upper bounds need a derivative disposition.
Native global t maximum is cached process-wide, so every override starts a fresh
native process.

Both currents retain the charged-pion decay constant; NC has its explicit
factor one-half and uses neutral-pion mass in the total pion-nucleon table and
TLim. Native W/threshold/y-limit conventions retain the charged pion where the
source uses it. There is no CKM factor. Ma, beta, support, masses, portable pion
table and construction constants are inputs; no native callback or production
file access is used. Malformed input, missing tables and physical zero remain
distinct. Off-shell contexts are explicitly rejected by this first profile.

The pion table's low-P factor, first-knot jump and high-end entry-59 selection
are preserved. Native HadXS uses Eπ², so large t can yield nonzero values again
at negative pion energy. The point kernel preserves this compatibility behavior.
A positive-pion-energy total chart must declare a cap restriction or implement
that additional branch explicitly; it cannot silently discard it for arbitrary
XML controls. Table attribution follows the [original RS report](COHERENT_RS_PORT.md).

The proposed total chart uses t/Pπ/Q², with Jacobian
Pπ/(2 M E ν Eπ), explicit pion-table panels, live lepton/W/rectangle bounds and
an endpoint-gated inverse of tmin. Native only applies its lower physical t
root. The inverse must return the entire q interval when t≥tmin(qhi); using the
turning-down q+(t) formula alone would invent an upper-t veto. The
[independent source proof](../../audit/full-port-execution-2026-10-31/review-dfr-geometry/inverse.md)
records this distinction. The initial deterministic integral is a prototype:
raw-rule numerical errors are unknown, and its total value/refinement/XML
qualification remains in progress. No full P16 or named-tune claim follows.
