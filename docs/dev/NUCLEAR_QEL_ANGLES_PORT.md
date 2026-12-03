# Fixed-state incoming-beam COM coordinates

`nuclear_qel_angles` rotates the validated fixed nuclear-state LS CC COM
integrand to a beam-aligned COM frame. This first slice supplies a differential
measure and exact azimuth support. An angular total and nuclear-state average
remain unqualified. It uses the same four binding modes, BBA07/Dipole provider,
six probe flavors, native phase cuts and species count as
[the fixed-state kernel](NUCLEAR_QEL_COM_PORT.md).

Let k* be the incoming massless neutrino energy in the COM frame and p* the
outgoing lepton momentum magnitude. For the lepton cosine μ relative to the
incoming beam in that frame,

```
Q² = 2 k* E_lepton* - m_lepton² - 2 k* p* μ
|dQ²/dμ| = 2 k* p*
dΩ* = dμ dφ_beam* = d cosθ_native* dφ_native*
dσ/(dQ² dφ_beam*) = [dσ/(d cosθ_native* dφ_native*)] / (2 k* p*)
```

The solid-angle equality follows from an orthogonal rotation at each fixed
initial state. The rotation and its Jacobian remain live when that state
changes. The API returns GeV⁻⁴ per nucleus, with one explicit component.
Multiplying by dQ² dφ gives a GeV⁻² cross section. This differs from a lab-angle
Jacobian and is not an event-proposal weight.

The z axis is the COM incoming beam. The x axis lies along the component of the
COM-to-lab boost perpendicular to that beam, so φ=0 maximizes the outgoing lab
lepton energy. The y axis completes the right-handed frame. At an exactly
collinear boost, x=(1,0,0) and y=(0,1,0) are the declared convention. Transverse
state derivatives at that coordinate degeneracy are not promoted. The native
negative-z and zero-boost axis conventions remain explicit in the map back to
the fixed-state evaluator.

At fixed Q² the lab lepton energy has the form `A(Q²)+B(Q²) cosφ`, with B≥0.
The native vetoes therefore impose the following energy bounds:

- Bound q0-tilde>0 gives `E_lepton < E_nu - epsilon`, where
  `epsilon = E_hit_onshell - E_hit_bound`.
- Bound Pauli blocking gives
  `E_lepton <= E_total_lab - sqrt(m_final²+kF_final²)`.
- Q²-tilde>0 gives
  `Q² + 2 epsilon (E_nu-E_lepton) - epsilon² > 0`, an upper or lower energy
  bound according to the sign of epsilon. At epsilon=0 it reduces to Q²>0.

These bounds intersect one azimuth interval in [0,π]. Reflection through the
beam/boost plane gives a second interval with the same integrand and measure;
`azimuth_interval` returns multiplicity two. Empty support is distinct from an
invalid state. Collinear B=0 gives either the full azimuth or an empty interval,
without dividing by zero. Strict/inclusive endpoint differences have zero
continuous measure; exact topology changes are not asserted smooth.

The original COM source uses real form factors and Lorentz scalar products;
its dependence at fixed Q² is only through cosφ in this plane. The reflection
factor follows from that source contract, not from an assumed azimuth average.
The production interval code keeps absent bounds out of inactive infinite AD
quotients and keeps acos endpoints out of inactive singular derivatives.

The native reference constructs the COM direction independently with ROOT
`TLorentzVector` boosts and `TVector3` rotations, then calls unchanged linked
`ComputeFullQELPXSec`. It exports the requested Q², beam azimuth, native angles,
Jacobian, native cross section and outgoing four-vectors. The source and
runtime are pinned; no nuclear sampling or native source mutation occurs.

[Coordinate evidence](../../audit/full-port-execution-2026-10-31/nuclear-qel-angles/coordinates-v1/summary.json)
contains 972 native points for C12 all six flavors and Ar40 muon probes, all
four binding modes, three momenta, five transfer/azimuth choices, both Pauli
settings, and additional negative-removal states. Values agree within 2.49e-14
relative; four-vectors and the solid-angle Jacobian agree independently. The
analytic azimuth interval classifies every sampled native nonzero/zero point.
Unit checks also verify the coordinate determinant and reflection symmetry.

[The XML bridge](../../audit/full-port-execution-2026-10-31/nuclear-qel-angles/xml-v1/summary.json)
uses the previously independent native two-step differences for all 42 FF/rate
XML controls across ten fixed states. The coordinate rotation and Jacobian do
not depend on those controls, so the native differences transform by the same
explicit Jacobian. Native input/output, binary and loaded-image receipts are
verified before reuse. This bridge does not claim new geometry/state derivative
validation or an angular integral. Earlier native receipts retain their exact
original source identities.

Raw differential errors are unavailable (`NaN`). The next step is to solve the
moving Q² roots where an azimuth interval opens, closes or changes its active
bound; integrate the resulting panels with independent refinement and native
angular projection; then compose the deterministic LocalFGM state measure.
The native integral average and the event generator's state-dependent proposal
remain separate contracts, as described in the fixed-state port.
