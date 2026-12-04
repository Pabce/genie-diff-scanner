# Ordinary MAID outgoing-lepton point density

[`maid_projection.outgoing_density`](../../src/genie_diff_scanner/models/maid_projection.py)
uses the stationary physical-mass map from outgoing lepton energy and cosine
to W and Q², multiplying the owning density by `2 M p_in p_out / W`.
The measure is d²σ/(dE′ dcosθ), GeV⁻³ per hit nucleon; divide by 2π for a
density per steradian. Physical masses remain separate from fitted resonance
and helicity masses. Child failures remain failures, and zero outgoing momentum
is outside the regular projection chart.

The [bounded seal](../../audit/full-port-execution-2026-10-31/maid/default-projection-seal-v1/seal.json)
verifies 3,668 native values: 524 per ordinary profile, comprising `Default`,
`DirectAS-MAID2008`, `DirectAS-MAID2007Width`, `DirectAS-FullMAIDWidth`,
`DirectAS-PiNChannelBW`, `DirectAS-NoDRJoin` and
`DirectAS-MAID2008LuisComparison`. The recorded states include free p/n and all
six charged-lepton signs/flavors. Maximum projected-value discrepancy is
`8.162e-13`; the independent native Jacobian agrees within `1.410e-14`.

Only `Default` has XML derivative closure in this seal. Its 56 matched
E=4 GeV electron states inherit the complete 380 regular columns from the
[immutable density seal](../../audit/full-port-execution-2026-10-31/maid/default-density-seal-v1/seal.json).
The physical map and Jacobian are independent of these XML controls. Direct
projection JVPs agree with the transported full Jacobian within `2.817e-12`
scaled. All 760 two-step native point differences are reconstructed from the
verified prior archive and transported through the native Jacobian; maximum
scaled discrepancy is `1.6361e-5`, below the unchanged `2e-5` gate. The 48
provider-availability boundary controls remain excluded.

Two isolated production proofs check value, JIT, JVP and every VJP component
using all 380 regular coordinates, without native libraries, processes or
reference-repository reads. Three focused geometry/status tests pass. The
[independent source review](../../audit/full-port-execution-2026-10-31/review-maid-projection/result.json)
checks the determinant and status propagation. The final seal binds the
immutable elementary fixture and all 1,523 prior XML native vectors to the
seven new owning-projection requests and both operator inputs. Two sealer-only
bookkeeping failures—an inherited test count and a review-file basename—are
preserved; scientific sources, arrays and gates were unchanged.

No E′/cosine or physical-mass derivative, finite bin, total, nuclear fold,
other-provider XML or tune-dispatch qualification is implied. The other six
ordinary profiles have point-value evidence here. Raw gradients remain
unqualified outside the explicitly selected regular neighborhoods.

The [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-projection/results-v1/result.json) verifies all 1,523 inherited XML vectors, seven fresh projection vectors / 3,668 rows, the 56×380 Jacobian and both full 380-coordinate operator proofs. No qualification scope is expanded by that review.
