# Stationary nuclear MAID with RS providers

[`maid_rs_nuclear.density`](../../src/genie_diff_scanner/models/maid_rs_nuclear.py)
composes the accepted elementary RS-provider density with the native hit-species
count, once. The measure is dσ/(dW dQ²), GeV⁻⁵ per nucleus. The physical hit
four-momentum is stationary and on shell; the native parent is evaluated without
the assume-free bit, with Pauli blocking explicitly disabled. The reference
also evaluates the same state with that bit set to verify the species factor.

The four explicit profiles are `DirectAS-RSOriginal`,
`DirectAS-RSOriginalP33`, `RSOriginalP33`, and `RSOriginalP33-QStar` under
`G21_11m_00_000`. They preserve the MAIDW2 response, actual nested helicity
providers, separate native pole masses, and the selected longitudinal convention.
There is no parent RS fallback in this profile.

The [bounded seal](../../audit/full-port-execution-2026-10-31/maid/nuclear-rs-seal-v1/seal.json)
covers C12, Ar40 and Fe56 with proton/neutron hits:

- 1,440 native value states across the four profiles and all six charged-lepton
  signs/flavors, including configured-cut and below-threshold zeros. Every
  state passes the native normal/assume-free species-count identity.
- For `DirectAS-RSOriginal`, all 92 elementary XML partials transport through
  the exact static count at 56 matched E=4 GeV electron states per target.
  The seal rechecks the immutable elementary native payloads and all 184
  inherited finite-difference comparisons before applying this transport.
- Five controls also have fresh native two-step checks on all 168 nuclear
  states: owning scale, pion mass, density DeltaMass, and each species'
  RSVectorMass. Actual readbacks and unchanged provider/kinematic branches are
  required at every perturbation.
- Two isolated native-free proofs evaluate the real nuclear production entry
  on Ar40 protons and Fe56 neutrons, with all 92-coordinate JVP/VJP comparisons
  to the transported full Jacobian. Two focused tests cover composition and
  invalid-versus-zero behavior.

The [independent source review](../../audit/full-port-execution-2026-10-31/review-maid-rs-nuclear/source.json)
checks the once-only count, native target/provider assertions, physical masses
and child-status propagation. The final seal binds fixture and derivative
inputs to the already immutable elementary seal and the new native cache;
later profiles appended to a shared progress file cannot change that identity.

The [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-rs-nuclear-results/result.json)
checks all fresh native rows, inherited stencils and both full-coordinate
operator arrays against that sealed identity.

Raw gradient status remains unqualified. The numerical receipts apply to the
listed profiles and matched states only. They do not cover nuclear momentum,
binding, Pauli effects, sampled or deterministic nuclear averaging, nuclear
totals, outgoing-lepton projections, arbitrary targets, or tune dispatch.
The other three provider XML campaigns remain separate from their value checks.
