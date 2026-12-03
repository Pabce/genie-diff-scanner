# HEDIS LO finite-bin profile

The continuous 16×16 LO construction now has a bounded finite-bin qualification
for two C12/proton channels at E=10,000 GeV: electron-neutrino CC valence d→u and
NC valence d→d. The requested bin is W∈[1.8,6] GeV and Q²∈[20,400] GeV²;
Xsec-Wmin=2 GeV trims its lower W edge. Rho=0.03 and mass terms are enabled.
The results are per-nucleus GeV⁻²:

| Channel | Integral |
| --- | ---: |
| CC | 3.1238168344259605e-10 |
| NC | 6.311543638786414e-11 |

This integrates the native dx dQ² density with
x=Q²/(Q²+W²−M²) and Jacobian 2WQ²/(Q²+W²−M²)². It is a direct density
projection, distinct from GENIE's cached HEDIS total. All required table axes,
interpolation-cell crossings and the XML W boundary remain live. The outer W
rule splits at intersections of live x and Q² cells; each inner Q² rule splits
at the corresponding W-dependent crossings.

The implementation accepts only bins whose entire active rectangle is within
native weak-DIS kinematics. It checks the upper-W edge, where the Q² interval
is narrowest, together with the W and energy thresholds. Sampling quadrature
nodes alone is insufficient: a test explicitly covers an unsupported strip too
thin for the rule to hit. Malformed input is distinct from a valid empty bin.

Orders12 and20 agree to1.17e-12 in value and3.68e-12 in scaled gradients. All17
XML coordinates, including controls inactive in these channels, pass two native
finite-difference steps; the largest scaled discrepancy is2.87e-8. Native
point densities are checked at every positive-weight quadrature node. Three
support/measure tests and two isolated eager/JIT/JVP/VJP cases pass. The isolated
cases reproduce the saved17-coordinate Jacobians without native libraries,
processes or reference-artifact reads.

The [seal](../../audit/full-port-execution-2026-10-31/hedis/LO-integral-seal.json)
anchors70 native vectors/610,368 rows,8,470 generated tables,102 runtime images,
the complete source/configuration closure and the independent
[result review](../../audit/full-port-execution-2026-10-31/review-hedis-lo-integrals-result/REPORT.md).
Large native caches remain local; their hashes and the resumable validator are
versioned. The earlier insufficient-order analytic-measure test and the
whole-rectangle support repair remain preserved. No tolerance was relaxed.

Other bins, support-crossing projections, default400-point construction grids,
complete channel sums, nuclear motion, NLO and full tunes remain separate work.
