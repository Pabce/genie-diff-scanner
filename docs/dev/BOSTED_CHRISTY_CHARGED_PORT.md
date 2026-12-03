# Bosted–Christy charged-lepton point profiles

The named `BostedChristyEMPXSec/Fit` stationary point and outgoing-lepton
profiles accept electron, muon and tau probes of either sign. The
[charged-profile seal](../../audit/full-port-execution-2026-10-31/bosted-christy/charged-seal-v2/seal.json)
binds the new values and isolated proofs to the accepted
[free](BOSTED_CHRISTY_PORT.md) and
[nuclear](BOSTED_CHRISTY_NUCLEAR_PORT.md) XML evidence. This extends the static
probe selector only; it preserves the literal native response and its
configured support.

The native owning W/Q² expression uses a massless electromagnetic response
contraction for every accepted charged lepton. The outgoing coordinate map
uses the actual incident and final lepton masses, and the physical stationary
hit mass, with determinant `2 M p_in p_out / W`. Those geometry masses remain
independent of the fit XML masses PM/MP/AM/MD. This preserves the pinned
implementation; it is not a new massive response model.

The 384 native point/projection pairs use E=10 GeV, all six charged probes,
free proton/neutron and D/C12/Ar40 targets, both nuclear hit species, and
UseMEC off/on. Four W/Q² images per case are recorded in the fixtures. Maximum
relative differences are 2.70e-15 for d²σ/dW dQ² and 3.85e-12 for the outgoing
projection. The measures remain GeV⁻⁵ per target/nucleus and GeV⁻³ per
target/nucleus per unit cosine, respectively. Divide the latter by 2π for
per steradian.

All 146 free and 208 nuclear XML partials transport at the same fixed
E/W/Q² states: the native density body has no charged-probe dependence, and
the outgoing map has no represented XML dependence. The sealer independently
reconstructs all 708 prior two-step native derivative checks, verifies the
old sources against the exact selector and positive-ion schema bridges, and
binds the new projection determinants to the physical masses. The
[independent source review](../../audit/full-port-execution-2026-10-31/review-bosted-charged-transport/source.json)
limits this argument to matched states and unchanged acceptance branches.
No new native finite-difference campaign is implied by the transport.

Five isolated production groups check combined point/projection values,
JIT, JVP and VJP for every represented XML coordinate: free neutron μ−,
free proton τ+, deuterium τ−, carbon μ+, and argon τ+. Each uses explicit
portable inputs without native processes, libraries, imports or reference
repository reads. The complete earlier electron/positron receipts remain
available separately.

Raw derivative statuses remain unqualified unless the specific external
receipt applies. These checks do not qualify kinematic or physical-mass
derivatives, new finite bins or totals, arbitrary targets, moving nuclear
states, native `Default` construction, or tune dispatch. In particular, the
native uninitialized integrator member and low-W free response defect remain
excluded. Existing electron finite-box certificates are unchanged and are
not automatically extended to other charged leptons.
