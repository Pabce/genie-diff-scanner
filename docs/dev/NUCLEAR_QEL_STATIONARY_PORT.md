# Stationary nuclear CCQE angular dependency

`models/nuclear_qel_stationary.py` implements an isolated stationary state
interface. Its `State` has removal energy, nuclear masses and Fermi momenta;
spatial momentum is identically zero and is not a coordinate. The bounded
profiles below have independent native value and derivative evidence. The
module does not implement a nuclear-state average, native
high-energy dispatch or a complete tune total.
The native fixture directly selects `LwlynSmithQELCCPXSec/Dipole` with its
resolved BBA07/Dipole form factors after G21 bootstrap; this is a direct-model
profile, not a claim that G21 tune dispatch selects that model.

The two-body kinematics uses the bound invariant mass while the fixed-state
native contraction retains physical form-factor masses and the shifted
transfer. Native q0, spacelike-transfer and optional Pauli constraints become
live lower Q-squared bounds. Azimuth integrates to 2*pi and the angular
Jacobian is `1/(2 E_star p_star)`. The source-only derivation is recorded in
[the retained-removal contract](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/high-energy-source-plan-v1/contract.md).

Threshold equality and active support-boundary ties remain outside ordinary
derivative claims. Raw errors are NaN and successful gradient statuses remain
unqualified, including zero rate. No unrestricted transverse-momentum
derivative is implied by the stationary interface. Invalid child parameters
remain invalid even below threshold.

The original development reference accepts exactly stationary inputs and calls
the unchanged linked-native adaptive two-angle oracle. A separate fixed-rule
observer uses the native affine lab-lepton energy to place unsquared q0,
Pauli and shifted-transfer cut roots. Its cubic-mapped linear-Q² and ordinary
azimuth quadratures are independent of the pure one-dimensional log-Q² rule.
Neither observer changes GENIE source, ABI or configuration files.

The first value pilot passed all 30 C12 native comparisons: six neutrino and
antineutrino flavors at .8 and 12 GeV with removal energies -.03 and .0317 GeV,
plus the other three binding modes for muon neutrinos and antineutrinos.
The largest native relative difference is 6.32e-12; order 32 to 64 changes
are at most 2.05e-15. Below-threshold tau states remain exact physical zeros.
The independent [source review](../../audit/full-port-execution-2026-10-31/review-nuclear-qel-stationary/support-derivation.md)
found no support, mass or angular-Jacobian defect in this stationary domain.
All 42 XML coordinates pass two native finite-difference steps across seven
`UseNuclearModel`/Pauli fixtures: six signs/flavors at r=0 (E=.8 GeV for electron
and muon flavors, 12 GeV for tau), plus nu_mu at E=.8 GeV and r=1.3 fm.
Energy and removal derivatives are checked at each fixture; the radius
derivative is checked only at the interior r=1.3 fm point. The largest scaled
native derivative difference is 1.34e-7, below the 5e-6 gate. The metric is the
absolute derivative difference times `max(abs(coordinate),.1)`, divided by the
nominal cross section. All integrated gradients refine from order 32 to 64
within 1.72e-14 in that metric. Other binding modes have value evidence only.

The first campaign preserved one failed native inner-azimuth quadrature in a
small removal stencil. A generic fixed-angular retry also failed its baseline
gate: at zero transverse boost its squared cut equation could lose a double
root through a negative rounded discriminant. That observer was not promoted
on this new domain. The separate stationary observer solves the original
affine cut equations directly. It agrees with all 30 adaptive value fixtures
within 6.32e-12, with native 64/32 to 128/64 value refinement below 6.07e-14.
Removal and radius derivative refinement is below 2.62e-11. Both failed
profiles remain recorded in
[the recovery notes](../../audit/full-port-execution-2026-10-31/nuclear-qel-stationary/observer-recovery.md).
The pure physics kernel and acceptance thresholds were unchanged.

The independent [fixed-observer review](../../audit/full-port-execution-2026-10-31/review-nuclear-qel-stationary-fixed/REPORT.md)
checked the cut signs and angular Jacobian. A host arithmetic audit of 1,317
recorded native states confirmed unchanged active-support branches through the
stencils, including the internal `weak_q2_limits` maxima. Exact competing
ties, microscopic rounding-neighbor topologies and transverse-momentum
derivatives remain excluded. These bounded records do not confer runtime
gradient acceptance on arbitrary fixed quadrature inputs.

Six focused support/measure/status tests passed. Four isolated cases passed
eager, JIT, JVP and VJP checks with unusable GENIE/XML/PDG paths and no native
physics libraries loaded. This includes an open below-threshold tau zero.
The [seal](../../audit/full-port-execution-2026-10-31/nuclear-qel-stationary/seal.json)
locks the accepted evidence, failed profiles, native runtime, source reviews
and portable processing identities.
