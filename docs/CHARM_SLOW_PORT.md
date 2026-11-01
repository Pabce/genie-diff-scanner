# Slow-rescaling inclusive charm density

The pure `charm_slow` kernel follows native `SlowRsclCharmDISPXSecLO/CC-Default`,
including its Bjorken-x slow-rescaling variable, selected PDF backend, isospin,
antineutrino valence removal, quark masks and target-species multiplicity.
The native growing W-propagator factor is preserved. Values are GeV⁻² per dxdy
for the selected target contribution; stationary nuclear species are not a
nuclear-motion average.

The [bounded density seal](../audit/full-port-execution-2026-10-31/charm-slow/density-seal-v1/seal.json)
covers 800 native values in GRV98LO and BYPDF profiles: all six signed neutrino
flavors, free-proton/neutron ions, C12/Ar40 hit species, native current/quark
vetoes and assume-free-nucleon cases. Maximum relative discrepancy is
6.05×10⁻¹⁶, with identical zero masks.

The three charm XML controls and four additional BYPDF controls pass 20
two-step native derivative checks on 36 C12 states per profile. The BYPDF
derivative profile explicitly uses PDF-Q2min=0.91 GeV². Maximum scaled native
discrepancy is 2.41×10⁻⁹ against the fixed 3×10⁻⁵ gate. Four tests and two
isolated eager/JIT/JVP/VJP proofs pass without native physics runtime access.
The proofs use the identified GRV98 asset and fixed interpolation topology.

An [independent saved-result review](../audit/full-port-execution-2026-10-31/review-charm-slow/density-results/result.json)
verified 44 native vectors, 2,312 rows, runtime/configuration identities and
every saved derivative stencil. Its explicit topology-asset continuity check
is included in the 914-file seal. The pre-run observer override repair and
source-path bookkeeping failure remain preserved.

Kinematic derivatives, finite bins, native totals, moving nuclear states and
complete tunes remain unfinished. The separate `charm_slow_integrals` module
is under qualification and is not covered by this density seal.
