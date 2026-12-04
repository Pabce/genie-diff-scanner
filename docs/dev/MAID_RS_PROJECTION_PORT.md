# RS-provider MAID outgoing-lepton point density

[`maid_projection.outgoing_density`](../../src/genie_diff_scanner/models/maid_projection.py)
maps the named stationary, free-hit MAIDW2 response to outgoing energy and
lepton cosine. It preserves physical incident, final and nucleon masses
separately from fitted resonance and helicity-provider masses. The measure is
d²σ/(dE′ dcosθ), GeV⁻³ per free selected nucleon; divide by 2π for a density
per steradian. The exact determinant is `2 M p_in p_out / W`.

The [bounded seal](../../audit/full-port-execution-2026-10-31/maid/rs-projection-seal-v1/seal.json)
contains 800 owning-native `WQ2`/`Tlctl` comparisons across
`DirectAS-RSOriginal`, `DirectAS-RSOriginalP33`, `RSOriginalP33` and
`RSOriginalP33-QStar`, resolved under `G21_11m_00_000`. Each profile has
144 E=10 GeV proton/neutron states covering all six charged-lepton signs and
flavors and four representative resonances, plus the 56 E=4 GeV electron
states from the elementary XML campaign. Missing-provider zeros remain zeros.
Maximum outgoing-value disagreement is `6.905e-13` relative; the native
Jacobian comparison is within `1.410e-14`.

For `DirectAS-RSOriginal` only, all 92 represented XML coordinates are checked
at the matched E=4 states. The native coordinate map has no represented XML
dependence, so the immutable elementary native finite differences multiply
by the independently checked native Jacobian. Direct JAX projection JVPs
for every column agree with that composition to `2.830e-12` scaled. All 184
transported native comparisons pass the unchanged `2e-5` gate, with maximum
`1.634e-5`. Two isolated native-free production proofs check values, JIT,
all-coordinate JVP and every VJP component against the saved full Jacobian.
Two focused tests exercise the separate mass/provider convention, live
provider response, missing-provider zero and singular endpoint rejection.

The seal verifies the prior immutable fixture and first-profile record,
reconstructs its native stencils from 371 archived native vectors, and binds
all new projection fixtures to their exact requests, output bytes, runtime
images and active XML namespace. Other profiles may append to the original
campaign without changing these sealed inputs. The
[source review](../../audit/full-port-execution-2026-10-31/review-maid-rs-projection/source.json)
checks the physical-mass map and conditional XML transport; its original
fixture-linkage requirement is implemented by the final sealer. The
[independent resolution review](../../audit/full-port-execution-2026-10-31/review-maid-rs-projection/resolution.json)
rechecks all 184 transported stencils, both complete operator arrays and their
immutable fixture/payload links, closing that provenance finding.

Raw gradient status remains unqualified; the receipts certify only the
listed matched states and XML directions. This is a point density, not a
finite angular or energy-bin average. No physical-mass or kinematic derivative,
other-provider XML, nuclear motion/fold, total, RS fallback, or tune-dispatch
qualification is inferred. The same source also exposes an ordinary-provider
branch whose separate ongoing campaign is not promoted by this seal.
