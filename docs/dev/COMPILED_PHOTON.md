# Compiled native-chart photon interfaces

`compile_model` supports the ordinary `genie::PhotonRESPXSec/Default`
and `genie::PhotonCOHPXSec/Default` models with explicit manifests. The
ordinary chart variables are dimensionless, and E is in GeV. The
finite-bin and full-chart projections integrate the density in its own
chart measure. No further Jacobian or nuclear count is applied.

| Observable | Point columns | Measure |
| --- | --- | --- |
| `d2Sigma_dn1dn2` | E, n1, n2 | GeV⁻² per dn1 dn2 |
| `n1n2_bin` | E, n1 lower, n1 upper, n2 lower, n2 upper | GeV⁻² per nucleus |
| `d3Sigma_dn1dn2dn3` | E, n1, n2, n3 | GeV⁻² per nucleus per dn1 dn2 dn3 |
| `support_split_total` | E | GeV⁻² per nucleus |

For PhotonRES, use CC, process `PhotonResonance`, a stationary p/n hit
in C12 or Ar40, a signed neutrino and a channel string such as
`outgoing_pdg=211`. The signed charged-lepton and pion tags are explicit.
The native assume-free return yields per-nucleon density. Otherwise the
native species factor gives a per-nucleus density. The twelve SF table
SHA-256 identities are declared in the manifests. Provide the pinned
local assets and adjust the directory path if needed. The loader verifies
the file bytes and retains the native not-a-knot spline and signed,
asymmetric zero-neighbor branch.
[Ordinary manifest](../../config/photon-res-default.json) ·
[Pion bin](../../config/photon-res-pion-bin.json) ·
[Charged bin](../../config/photon-res-charged-bin.json)

PhotonRES represents `Xsec-Wmin`, `Q2Grid-Min` and `XGrid-Min`.
The charged-lepton tag leaves Wmin inactive. It remains a represented
manifest/runtime value but is excluded from derivative selection. The
pion tag exposes all three controls. The adapter preserves the raw value
and status, including signed or unqualified values, and rejects XML
operators at detected cut or spline coincidences, flux poles, and
outgoing-mass branch boundaries. Ordinary derivative availability applies
to regular regions above those mass branches. Full and selected products
contract the small forward Jacobian with the supplied vector. This
avoids compiling a reverse traversal of the quadrature.

The RES finite bins use 8/4 to 16/8 refinement by default. The two saved
interactions are C12 proton hit, νμ, π⁺ and C12 neutron hit, νe, μ⁻.
The accepted chart is E=10⁵ GeV, n1 from −0.5 to 0.4, and n2 from 0.3
to 0.45. The bin XML derivative contract requires that exact chart and
rule pair. A regular alternate bin or order can return checked values
with an unqualified derivative. Off-vector XML inputs in the fixed chart
can pass the numerical guards. The saved native FD comparisons cover
the two recorded nominal XML vectors and their stencils. The value and
XML derivative tolerances
are 2e-7 and 2e-6. The latter scales each derivative by the magnitude of
its XML parameter and divides by the value magnitude, with finite
fallback scales for zero. The JVP and VJP use the associated
absolute-weighted budgets.

For PhotonCOH, use CC and process `PhotonCoherent` with a signed neutrino
and no hit or final-tag selector. The native ion mass is the sum of its
nucleon masses and the coherent response includes its own Z². The
ordinary profile supports C12, Ar40 and Pb208. The full-support
observable is C12 νμ at 10⁵ GeV only. It uses the accepted stable
hyperbolic provider, log-propagator map, threshold panels and 32/8/8
production rule, with 40/12/12 refinement. The return remains the
production-rule value.

PhotonCOH has zero continuous owning XML coordinates. At successful
regular points its checked XML Jacobian has zero columns, its empty
JVP gives a zero tangent, and VJP returns an empty parameter vector.
`raw_prediction` preserves the underlying unqualified geometry gradient.
Neither point, total nor composition exposes log-energy, kinematic or
phase-two constant derivatives. The owning stochastic integral and named
tune remain separate qualification work.
[Coherent manifest](../../config/photon-coh.json) ·
[Native RES evidence](PHOTON_RESONANCE_PORT.md) ·
[Native COH density](PHOTON_COHERENT_PORT.md) ·
[Native COH projection](PHOTON_COHERENT_INTEGRALS.md)
[Compiled acceptance](../../audit/continuous-campaign-2026-11-09/resonance-photon-dark-tranche/photon/REPORT.md)
