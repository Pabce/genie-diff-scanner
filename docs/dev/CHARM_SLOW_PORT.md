# Slow-rescaling inclusive charm density

The pure `charm_slow` kernel follows native `SlowRsclCharmDISPXSecLO/CC-Default`,
including its Bjorken-x slow-rescaling variable, selected PDF backend, isospin,
antineutrino valence removal, quark masks and target-species multiplicity.
The native growing W-propagator factor is preserved. Values are GeV⁻² per dxdy
for the selected target contribution; stationary nuclear species are not a
nuclear-motion average.

The [bounded density seal](../../audit/full-port-execution-2026-10-31/charm-slow/density-seal-v1/seal.json)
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

An [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-charm-slow/density-results/result.json)
verified 44 native vectors, 2,312 rows, runtime/configuration identities and
every saved derivative stencil. Its explicit topology-asset continuity check
is included in the 914-file seal. The pre-run observer override repair and
source-path bookkeeping failure remain preserved.

Native totals, moving nuclear states and complete tunes remain unfinished.
Finite-bin evidence has its own scope below and does not extend the broad
density domain to arbitrary kinematic derivatives.

## Finite W/Q² bins

The [finite-integral seal](../../audit/full-port-execution-2026-10-31/charm-slow/integral-seal-v1/seal.json)
covers stationary C12 proton contributions for muon neutrinos at E=20 GeV:
W=[3,4] GeV with Q²=[.2,1.2] or [2,4] GeV², separately for GRV98LO and BYPDF
with its explicit .91 GeV² floor. The pure `charm_slow_integrals` calculation
retains the native dxdy-to-dWdQ² measure, PDF interpolation crossings, physical
support and species multiplicity. Results are GeV⁻² per selected C12 species.

All three/seven XML controls, log energy and four finite-bin edges pass 40
two-step five-point native derivative checks. The largest scaled discrepancy
is 1.966e-6 against the unchanged 3e-5 gate. Order 32→64 value refinement is
at most 3.655e-10; all-coordinate gradient refinement is at most 1.438e-6
against a 2e-6 gate. The failed coarser refinement campaigns remain preserved.
Independent native adaptive integration at three successively tighter
tolerances passes its status, error-budget and evaluation-cap checks; final
nominal pure/native discrepancy is at most 1.802e-9.

Three focused tests and two isolated all-coordinate eager/JIT/JVP/VJP harnesses
pass. Their saved Jacobians and scalar dot products are independently checked;
raw isolated operator arrays were not exported, so there is no independent
componentwise VJP claim. The [saved-result review](../../audit/full-port-execution-2026-10-31/review-charm-slow/integral-qualified-results-v1/result.json)
fully reconstructs the 172 small adaptive/derivative vectors (332 rows),
checks runtime/XML identities and re-sums 1,704,128 saved native-node ordinates.
It verifies the three preserved native-node archives and member hashes without
decoding every large node JSON record a second time. The seal binds 1,000 files
and preserves these review limits. Other flavors, targets, bin geometries,
native total integrators and nuclear-motion averages remain separate work.
