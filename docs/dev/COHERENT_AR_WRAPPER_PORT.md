# Alvarez–Ruso Interaction wrapper and live wave preparation

The pure Interaction wrapper adds the native production threshold, Bjorken x/y
support and unit conversion to the [direct current](COHERENT_AR_CURRENT_PORT.md).
Its five-fold result is GeV^-3 per nucleus, per final-lepton energy and both
solid angles. The optional polar-integrand measure includes
`2*pi*sin(theta_l)*sin(theta_pi)`; it is not an angular-bin average.

The wrapper keeps the physical PDG lepton/target masses separate from the
direct current's fm-unit masses and the convention masses used by the native
phase-space helper. In particular, the NC production threshold uses the
neutral pion while its y lower limit uses the charged pion. Malformed inputs
are not hidden by a rejected phase-space point. Raw gradients stay
`UNQUALIFIED`; successful values alone do not certify derivatives or quadrature.

The [wrapper value pilot](../../audit/full-port-execution-2026-10-31/coherent-ar/wrapper-pilot-v1/summary.json)
passes 17 points: all six neutrino/antineutrino flavors for C12 in each current,
two Ar40 muon-neutrino points, and three physical zeros. Fourteen are positive.
The maximum relative difference is 3.33e-11. Four focused tests check the
independent invariant, distinct NC surfaces, invalid-input precedence and
polar measure. These are explicit points, not arbitrary flavor/target domains.

`coherent_ar_prepared` extracts the five live wavefunction/stencil evaluations
from the sealed current. Its supplied fields must share every construction
input with the consuming current. High-level calls construct them inside the
differentiated graph. The
[source bridge](../../audit/full-port-execution-2026-10-31/coherent-ar/prepared-source-bridge-v1/result.json)
proves identical arithmetic AST after reinlining the original wave block and
removing the new exact energy-match guard. At two recorded C12 E=1 CC/NC points,
prepared/direct values and all five coordinate partials are bit-identical.

The [bounded Fourier proof](../../audit/full-port-execution-2026-10-31/coherent-ar/prepared-pilot-v1/summary.json)
uses two currents and two pion cosines relative to the momentum transfer.
Native currents reconstruct as a first harmonic within 2.00e-14, and three-node
versus six-node rate means agree within 1.68e-14. The independent
[azimuth review](../../audit/full-port-execution-2026-10-31/review-coherent-ar-azimuth/result.json)
derives the degree-two contraction on the ordinary noncollinear chart.
Projection nodes use `pi/6+2*pi*k/3` to avoid the native isolated backward-beam
special branch. This proof does not establish polar quadrature convergence.

The native wrapper caches its direct child by Interaction pointer. Reference
rows retain distinct Interaction objects to avoid stale flavor/target state;
within one projection, angular nodes share exactly the same pion energy. The
direct wavefunction cache's close-energy history caveat remains documented in
the earlier current slice.

Outgoing-lepton projection, finite bins and total integration remain in
development. No complete Alvarez–Ruso model or tune is qualified. In particular,
the default split total uses a stochastic inner integral; the optional unsplit
native wrapper reads an uninitialized factor. Neither behavior is replaced by
an apparently qualified numerical total here.

The [wrapper/live-wave seal](../../audit/full-port-execution-2026-10-31/coherent-ar/wrapper-seal-v1/seal.json) also anchors two isolated C12 CC/NC wrapper value/JVP/VJP cases. They reproduce the earlier direct-coordinate derivatives after the explicit unit conversion, with no GENIE/ROOT imports, libraries or reference reads. Their coordinate scope remains those two interior points.
