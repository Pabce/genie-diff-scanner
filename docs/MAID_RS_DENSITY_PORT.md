# DirectAS-RSOriginal MAID density

The free stationary `MAIDRESPXSec/DirectAS-RSOriginal` density is qualified
for the bounded profile in
[`rs-original-density-seal-v1`](../audit/full-port-execution-2026-10-31/maid/rs-original-density-seal-v1/seal.json).
The implementation is [`maid_rs_xsec.py`](../src/diff_xsec/models/maid_rs_xsec.py),
with the separately qualified RS helicity provider. It preserves the pinned
GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695` MAID response convention;
it does not alter the off-resonance longitudinal continuation.

The measure is dσ/(dW dQ²), GeV⁻⁵ per hit nucleon. The native construction
uses `G21_11m_00_000`, explicit A=1 proton/neutron ions and the assume-free bit.
Actual nested proton/neutron provider names, configurations and momentum
conventions are checked. The response uses `MAIDW2`, with no RS fallback
and no native RS W cap. Physical charged-lepton masses enter the native
kinematic veto, while the owning Hand-flux expression keeps its literal
massless angular relation.

The accepted evidence contains:

- 480 owning native density, width and line-shape points across the selected
  resonance labels, proton/neutron targets and six charged-lepton signs/flavors;
  maximum relative density difference 7.37×10⁻¹⁵.
- All 92 resolved continuous XML controls at two independent native steps on
  a 56-point E=4 GeV electron interior grid; maximum scaled derivative
  difference 1.634×10⁻⁵, below the declared 2×10⁻⁵ gate.
- Two isolated native-free value/JIT/JVP/VJP proofs, each carrying the entire
  92-coordinate vector, and four focused tests.

The 92 controls comprise four owning model controls, six parameters for each
of 13 density resonances, and five scalar controls for each separate RS
provider. Native BaryonResUtils pole masses remain distinct from density and
provider mass parameters. Source-inactive and locally zero columns are
retained in the explicit seal; an interior zero Wcut partial is not a
moving-boundary integral certificate. Smaller mass stencils were used only
after preserving the failed coarse comparisons, with unchanged production
formulas and acceptance gates.

The seal contains immutable native archives selected only for this completed
profile. The other RS density configurations continue in separate campaigns.
This result does not qualify their densities, outgoing-lepton projections,
integrals, nuclear motion, fallback composition, arbitrary support boundaries
or native cache history. All raw gradient statuses remain unqualified until
an explicit selected-profile receipt is applied. The established C12 modules
are unchanged.
