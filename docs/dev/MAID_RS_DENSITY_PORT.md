# RS-provider MAID densities

Four free stationary `MAIDRESPXSec` configurations are qualified for their
bounded density profiles. The implementation is
[`maid_rs_xsec.py`](../../src/genie_diff_scanner/models/maid_rs_xsec.py), using the separate
RS helicity provider. It preserves pinned GENIE
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695` and each selected P33/momentum
convention; it does not change the off-resonance longitudinal continuation.

| Native configuration | Immutable seal | Maximum scaled two-step XML difference |
| --- | --- | ---: |
| DirectAS-RSOriginal | [first profile](../../audit/full-port-execution-2026-10-31/maid/rs-original-density-seal-v1/seal.json) | 1.634×10⁻⁵ |
| DirectAS-RSOriginalP33 | [direct P33](../../audit/full-port-execution-2026-10-31/maid/rs-direct-p33-density-seal-v1/seal.json) | 1.592×10⁻⁶ |
| RSOriginalP33 | [P33](../../audit/full-port-execution-2026-10-31/maid/rs-p33-density-seal-v1/seal.json) | 1.299×10⁻⁶ |
| RSOriginalP33-QStar | [P33 QStar](../../audit/full-port-execution-2026-10-31/maid/rs-p33-qstar-density-seal-v1/seal.json) | 1.299×10⁻⁶ |

The measure is dσ/(dW dQ²), GeV⁻⁵ per hit nucleon. Native construction uses
`G21_11m_00_000`, explicit A=1 proton/neutron ions and the assume-free bit.
Actual nested proton/neutron provider names, configurations and momentum
conventions are checked. All four responses use `MAIDW2`, no RS fallback
and no native RS W cap. Physical charged-lepton masses enter the native
kinematic veto, while the owning Hand-flux expression retains its literal
massless angular relation.

Each configuration has 480 owning native density, width and line-shape
points over the selected resonance labels, proton/neutron targets and six
charged-lepton signs/flavors. Across 1,920 points the maximum relative
density difference is 7.37×10⁻¹⁵. Each profile checks all 92 resolved
continuous XML controls at two independent native steps on a 56-point
E=4 GeV electron interior grid: 736 comparisons in total, all below the
unchanged 2×10⁻⁵ gate. Eight isolated native-free value/JIT/JVP/VJP proofs
carry the full 92-coordinate vector; the shared four focused tests pass.

The 92 controls comprise four owning model controls, six parameters for
each of 13 density resonances, and five scalar controls for each separate
RS provider. Native BaryonResUtils pole masses remain distinct from density
and provider mass parameters. Source-inactive and locally zero columns are
retained explicitly. A zero interior Wcut partial is not a moving-boundary
integral certificate. Smaller mass stencils followed preserved coarse
failures, with unchanged production formulas and acceptance gates.

Each seal contains only its completed profile's immutable native archives,
fixtures, full Jacobian, two-step results and isolated operator linkage.
The four seals bind 1,482 native vectors and 84,688 rows, including nominal
and perturbed requests. The first profile has an independent
[saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-rs-density/rs-original-results-v1/result.json).

These density seals do not themselves qualify outgoing projections,
integrals, nuclear motion, fallback composition, arbitrary support
boundaries or native cache history. Such observables require their own
receipts. All raw gradient statuses remain unqualified until an explicit
selected-profile receipt is applied. The established C12 modules are
unchanged.

The [independent additional-profile saved review](../../audit/full-port-execution-2026-10-31/review-maid-rs-density/additional-results-v1/result.json) verifies all three new profiles: 1,110 native vectors / 63,432 rows, 552 finite-difference checks and six full 92-coordinate operator proofs, with no finding or new scientific run.
