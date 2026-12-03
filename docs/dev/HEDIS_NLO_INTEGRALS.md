# HEDIS NLO finite-bin profile

The raw `hedis_nlo_integrals` adapter integrates the complete live massless
NLO channel density over finite W and Q² rectangles. It shares the qualified
LO interpolation-cell geometry. Every XML-dependent table, the W minimum,
energy and four bin edges remain inside the differentiated calculation.
Only rectangles wholly within native support are accepted. Invalid inputs and
failed construction cannot become physical zeros when the active bin is empty.

The initial continuous CSMS/HERA profile is a deuteron target with a stationary
proton hit, electron-neutrino CC/NC down-valence channels, E=10⁴ GeV,
W=[2,50] GeV, Q²=[150,3000] GeV² and Wmin=3 GeV. Results are in GeV⁻²
per selected target channel. Numerical SF grids are 8×4; coefficient quadrature
is 128. This finite-density projection is distinct from the native cached total.

The 8→12 outer-rule comparison failed the fixed refinement gates and remains
preserved. The continuation reused the complete 12-point CC result and compared
12→20 rules: value changes are at most 1.82×10⁻⁹, and scaled changes across
all 22 derivatives are at most 1.68×10⁻⁸. Direct native density projections
agree within 1.18×10⁻¹¹. Nine guard tests and two isolated eager/JIT/JVP/VJP
cases pass; the latter load no native physics runtime.

All 17 XML coordinates plus energy and four bin edges pass 44 two-step native
finite-difference checks, with maximum scaled discrepancy 3.27×10⁻⁷ against
the fixed 2×10⁻⁵ gate. Independent unsplit adaptive integration of the native
density passes at three tolerances; the final discrepancy is 2.09×10⁻¹⁰,
with native status zero and about 400,000 evaluations per channel. The
[bounded seal](../../audit/full-port-execution-2026-10-31/hedis/NLO-integral-seal-v1/seal.json)
verifies 13,764 files and 97 unique native vectors. An
[independent saved-result review](../../audit/full-port-execution-2026-10-31/review-hedis-nlo-integral-results/result.json)
reconstructed the numerical checks and runtime provenance without repeating
the calculations. This qualifies only the stated continuous massless profile.
Massive schemes, full totals and complete tunes remain open. Raw gradient
status remains unqualified and the reported quadrature error remains unknown.

The [development checkpoint](../../audit/full-port-execution-2026-10-31/hedis/NLO-integral-development-v1/result.json)
records completed artifacts. Independent source reviews cover the
[integral adapter](../../audit/full-port-execution-2026-10-31/review-hedis-nlo-integrals/result.json)
and [adaptive observer](../../audit/full-port-execution-2026-10-31/review-hedis-nlo-integrals/adaptive-observer-source.json).
