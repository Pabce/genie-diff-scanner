# Regular fresh MAID totals

The separate `maid_integrals.regular_total` computes a fresh integral of the
pinned GENIE `MAIDRESPXSec` WQ² density, in GeV⁻² per hit nucleon. Its source
measure follows `MAIDRESXSecFast::IntegrateDirect`; the model and native
reference remain attributed to the GENIE Collaboration at commit
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.

The first qualification campaign covers Default MAIDW2/PionOnly P33 at 4 GeV,
for an electron on a free proton and a positron on a free neutron under the
actual `G21_11m_00_000` construction. Both targets are represented by explicit
A=1 ions with the assume-free bit exported. This is a per-resonance fresh
total, with all unobserved W and Q² integrated; it is not a full resonance sum,
a nuclear fold, or equivalence to native spline/cache history.

The rule retains live pion-threshold and Wcut boundaries, the massive native
Q² range, and the owning Hand-flux upper support. W panels resolve the live
resonance mass and width with a squared panel map; Q² uses a logarithmic map.
Artificial resolution cuts retain the common endpoint tangent when absent or
coincident. Every active child status is preserved in the integral result.

The checked regular domain requires weighted PionOnly with an active DR join,
positive finite pion mass and resonance width, a resonance pole above the
physical pion threshold, and Wcut below the native W maximum. The configured
Q² floor must dominate the largest kinematic lower bound, while the complete
upper interval remains open. The native pion pseudothreshold must lie at or
below native Wmin, including when the high-W branch is empty. Otherwise the
profile is explicitly unsupported rather than silently dropping the native
low-W branch. A valid empty interval remains a physical zero.

The full 36-coordinate vector contains ten model/selected-P33 controls and
thirteen controls in each independently resolved proton/neutron helicity
provider. Other resonance controls and non-P33 fits account for 392
source-inactive entries in the 428-coordinate density manifest. This
selected-P33 disposition does not qualify those entries for other resonances.
Native readbacks keep density DeltaMass/DeltaWidth/DeltaXr and each provider's
DeltaMass in separate namespaces.

Pure 20×32 to 32×48 rule refinement passes with relative value change
1.91e-9 and maximum scaled change across all 36 derivatives of 1.52e-7.
Two isolated native-free proofs pass eager/JIT values and all-coordinate
JVP/VJP. All 36 selected controls pass two native finite-difference steps, with
maximum scaled error 8.65e-8. The
[final source/runtime/payload seal](../../audit/full-port-execution-2026-10-31/maid/integral-p33-seal-v1/seal.json)
verifies 171 native configurations containing 315 rows, 102 loaded-image
identities, all finite-difference readbacks and both isolated proofs.

Independent native adaptive values use the owning full W geometry and linear
Q² mapping, without the pure rule's pion trim, resonance panels, logarithmic
map or Hand-bound contraction. The observer calls the unchanged owning XSec
at each ordinate and exports requested tolerance, reported error, status,
evaluation count and signed-sample count. Status zero alone is insufficient:
the evaluation cap and relative error budget must also pass. Fixed Gaussian
native values and derivatives are a separate numerical reference.

Four focused tests include independent area and moving-boundary checks plus
the pseudothreshold-domain regressions. Earlier coarse derivative refinement
and the original overly broad pseudothreshold certificate are preserved.
The guard-only repair leaves accepted ordinates exactly unchanged and is
independently reviewed in
[the guard resolution](../../audit/full-port-execution-2026-10-31/review-maid-integrals/guard-resolution.json).

A separate [massive-lepton seal](../../audit/full-port-execution-2026-10-31/maid/integral-massive-p33-seal-v1/seal.json)
adds a muon on a free proton at 4 GeV and an antitau on a free neutron at
12 GeV, with the same Default P33-only contract. Its 156 native vectors contain
300 integral rows. All 36 selected XML controls pass two native steps
(maximum scaled error 8.69e-8); 20×32 to 32×48 refinement changes values by at
most 1.92e-9 and derivatives by 1.51e-7. Four independent adaptive comparisons
pass the status, error and evaluation-cap checks, and both complete
36-coordinate isolated JVP/VJP proofs pass. These two massive-lepton fixtures
do not qualify arbitrary masses, energies or threshold derivatives.

Raw gradient status and numerical error remain unqualified/NaN. Selected
receipts are required for any derivative or convergence claim. The separate
[four named RS-provider P33 totals](MAID_RS_REGULAR_TOTAL_PORT.md) each have a
20-coordinate qualification. Other resonances and unrepresented flavor/energy
profiles remain open; neither general phase-space boundaries nor all advertised
MAID selectors are covered by these bounded total slices.

The massive-lepton closure has an independent
[saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-integral-results/massive-v1/result.json)
covering all native records, derivative/refinement arithmetic and complete
isolated operators, with no new numerical runs.
