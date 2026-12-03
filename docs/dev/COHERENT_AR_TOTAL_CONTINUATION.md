# Full-support Alvarez–Ruso continuation

This package develops a deterministic C12, +14 NC, E=1 GeV full-support total.
It preserves the initial raw `coherent_ar_totals` implementation and its failed
4/4/16 → 6/6/32 pilot. Its evidence is under
`audit/full-port-execution-2026-10-31/coherent-ar/full-total-continuation-v1`.
An accepted final certificate requires every saved gate; intermediate values
and successful callback checks do not themselves promote a total or tune.

The original axis diagnosis separated the numerical failure: at e6/q6,
pion-polar 32 → 64 changed the total by 1.22e-12 relative, while energy 6 → 12
changed it by −21.7% and Q² 6 → 12 by −11.3%. Refining all three axes together
had obscured those different effects. Those native-only observations and all
old scientific outputs remain immutable.

## Chart and numerical policy

`coherent_ar_total_panels` uses linear outgoing-lepton energy and the same
live physical/native x-support intersections as the sealed total geometry.
It also splits the literal 85/315 MeV direct-current and optical-potential
formula joins. Optical omega is Epi − mpi + mpi(charged), so its joins differ
from direct Epi for a neutral pion. All four moving joins stay in the graph.
The unusual native low-energy Delta self-energy coefficient is preserved.

For each finite Q² interval, tmax = (Q²max−Q²min)/(s+Q²max−Q²min),
t = v tmax, Q² = Q²min + s t/(1−t). The Jacobian is
s tmax/(1−t)². The mapping scale s=0.02 GeV² is numerical policy. Both actual
support endpoints remain present; it is no tail cut or normalization factor.
The total measure is dEl dQ²/(2 E pl). The outgoing density already owns both
azimuth factors. Its ordinary q-frame pion azimuth uses the separately proved
three-node rule and retains the live direct/crossed Delta polar interfaces.

`coherent_ar_total_composite` permits different energy orders on the nine
sorted chart intervals. Zero-padded quadrature nodes are skipped exactly.
At the recorded profile six intervals are nonempty; the final three have
duplicate upper edges. The selected policy has orders
[12,12,12,24,12,12,2,2,2], Q² order 48 and pion-polar order 32, totaling
4,032 actual outgoing-density nodes. More energy points are allocated only
to the Delta-resonance interval. `panel_contribution` is an explicitly partial
diagnostic/checkpoint API: all six nonempty intervals must succeed before
their sum represents the full total.

The selected native value is **1.002230793773668e-12 GeV^-2 per nucleus**.
Numerical value and incident-energy derivative refinements are separate
receipts. The raw API retains `UNQUALIFIED` gradients and NaN numerical errors.
Refinement tolerances are empirical numerical checks, not rigorous bounds or
physics/model uncertainties. No CC, other target, arbitrary-energy or tune
qualification follows from this profile.

## Independent native evidence

The separate `coherent_ar_total_chart` observer obtains native XLim/YLim and
constructs independent GSL nodes/weights. It calls no current, XSec or Integral.
The mapped-coordinate difference is at most 4.0e-15 and outer-weight relative
difference 1.28e-14. Its independent El-weighted analytic support-area check
differs by 7.16e-16 relative. Actual densities come from the unchanged owning
native `AlvarezRusoCOHPiPXSec::XSec(kPSElOlOpifE)` callback.

The separate grouped observer reuses an Interaction only within a contiguous,
exactly identical (A,Z,current,probe,polar order,azimuth order,E,El) key.
Constants, PDG and configuration are immutable per process. Every key change
gets a fresh retained state; old groups are never retrieved from a map.
The owning wrapper's pointer cache and PDXSec's pion-energy wave cache were
audited together. All other kinematics, vertices, currents and contractions
are recomputed. No near-equal-energy 1e-10 reuse crosses groups or FD energies.
Ninety actual grouped/fresh values agree exactly, including reversed Q² order,
group returns, target/current/probe changes and below-tolerance energy changes.
The original observer, binary and receipts are unchanged.

This deterministic composition does **not** emulate the stochastic/default
COHXSecAR Integral or its defective unsplit numerical path. It uses the actual
ordinary native density over the complete native support. No events are made.

## Parameters and operators

The owning source audit finds **zero active continuous physics XML controls**
in the pinned direct AR call chain. Former Ro/Ma/a4/a5/b4/b5/fPi/fStar reads in
the wrapper are block-commented. ARConstants hardcodes its physics inputs and
uses native PDG masses. UseLookupTable is declared in XML but has no active
owning read. The four COHXSecAR reads configure that separate numerical
integrator. Exact file hashes, active read sites and cache dependencies are in
`source-controls-cache/audit.json`; registry membership alone is not activity.

The raw general kernel retains explicit continuous constants and geometry.
The separate `incident_energy_operator` binds those inputs and exposes only E.
Its exact custom JVP recomputes the raw forward derivative at the live E,
including all moving panels, nodes, Jacobians and wave preparation. The reverse
operator transposes scalar multiplication. No value or derivative is detached
or cached. Analytic tests check forward/reverse agreement and second derivatives.
This selected scalar operator does not certify a general all-constant Jacobian
or VJP, and its E derivative is not an XML-gradient result.

Actual native central differences use E=1±2e-5 and E=1±1e-5 with complete fresh
perturbed support and original constants. Every interval and batch is saved.
Native FD and pure energy/Q²/polar derivative convergence remain separate gates.

## Execution and resume

All expensive units acquire `out/full-port-heavy.lock` and release it with a
two-second gap. Native stages save each 256-row request/output, loaded-library
hashes and atomic receipts, with a 90-second call cap and explicit node/call
caps. Pure operators execute in isolated Python processes with stripped native
environment, blocked native modules/libraries/assets and declared JSON fixtures.
Each panel/operator has an atomic result and source/fixture identity, a
180-second cap and a 20-second stdout pulse. Controllers reuse verified stages;
an interrupted bookkeeping step does not require repeating intact science.

Focused tests cover full measure, live joins, mapping Jacobians/endpoints,
zero-padded failure skipping, invalid/physical-zero distinctions, panel
assembly, reverse AD and second derivatives. Native and scanner sources,
accepted C12 sources, production settings, shared ledgers and commits are
outside this package's mutation scope.
