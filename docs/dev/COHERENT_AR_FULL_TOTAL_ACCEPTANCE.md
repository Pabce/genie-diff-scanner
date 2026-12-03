# Complete-support coherent AR total

The deterministic ordinary-wrapper coherent-pion total is independently
accepted for **C12, positive muon neutrino, NC, E=1 GeV**, with the original
native constants. The [root acceptance](../../audit/continuous-campaign-2026-11-02/coherent-ar-total-review/acceptance.json)
combines the source, native-density, numerical-refinement, derivative and
isolated-operator checks. It supersedes the pending review status in the
immutable [implementation report](COHERENT_AR_TOTAL_CONTINUATION.md) only for
this bounded profile.

The native value is `1.002230793773668e-12 GeV^-2` per nucleus. The pure value
is `1.0022307937772676e-12`, differing by 3.59e-12 relative. Its incident-energy
derivative is `5.251220369090746e-13 GeV^-3` per nucleus.

## Complete support and numerical checks

All six nonempty intervals of the nine-interval live chart are included.
Energy orders `[12,12,12,24,12,12,2,2,2]`, transfer order 48 and pion-polar
order 32 require 4,032 outgoing-density nodes. The linear energy panels retain
both direct-current and optical-potential formula joins. The reciprocal Q²
map retains both actual support endpoints and its exact Jacobian. There is
no fitted normalization, tail truncation or additional azimuth factor.

Independent native chart and density readback reconstructs 14,976 outgoing
nodes across the value checks. Energy, transfer and polar value refinements
pass the 3e-6 gate. Their separate derivative refinements have value-scaled
absolute-panel differences 3.46e-8, 7.31e-8 and 3.99e-9. The earlier transfer
24-to-48 derivative failure, 2.16e-5, remains preserved; the selected 48-to-96
comparison passes. Refinements are diagnostics, not rigorous uncertainty bounds.

Native finite differences reconstruct the complete perturbed support at
E=1±2e-5 and E=1±1e-5 GeV: four totals, 16,128 outgoing nodes and 68 density
receipts. Independent summation gives value-scaled derivative errors
6.44e-10 and 6.64e-10, with step difference 2.02e-11. Small differences from
the agent's saved numbers reflect summation order before FD cancellation.
No native work was repeated for root review.

Thirty isolated operator receipts cover direct evaluation, JIT, Jacobian,
JVP and VJP for each of the six panels. Every panel is required in the sum.
These demonstrate the complete assembled scalar-energy result; they do not
measure a single-process full-total operator's performance. Isolated workers
loaded no native modules/libraries and made no forbidden asset accesses.

## Parameters and scope

The pinned owning call chain has zero active continuous physics XML controls.
Its former physics reads are commented out; ARConstants supplies fixed inputs
and PDG masses. The numerical controls of COHXSecAR configure a separate
integrator. The selected incident-energy derivative is not an XML derivative.

The custom scalar-energy JVP recomputes live forward AD, including moving
interfaces, quadrature geometry and wave preparation; reverse mode transposes
that scalar derivative. General constant-tree derivatives remain unqualified.
The raw APIs retain UNQUALIFIED gradient status and NaN numerical error.

This complete deterministic ordinary-density projection does not reproduce
the stochastic/default native `COHXSecAR::Integral`, its unsplit path, other
targets/currents/energies or complete tunes. The validated C12 regression
anchor and native source checkout are unchanged.

The grouped native observer was independently checked against 90 fresh-state
evaluations with exact equality. It reuses state only across contiguous exact
kinematic keys. The versioned resume wrapper verifies completed stages before
locking and relaunches no completed science. Its frozen execution manifest
remains separate from the physics certificate.

Candidate normalized archives and root byte-exact originals are both retained.
The [restore helper](../../audit/continuous-campaign-2026-11-02/coherent-ar-total-review/restore_native_originals.py)
verifies originals and restores only missing files with `--restore`.
