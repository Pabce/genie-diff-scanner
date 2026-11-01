# HEDIS NLO finite-bin development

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

All 17 XML coordinates plus energy and four bin edges are undergoing fresh
native finite-difference checks. Independent unsplit adaptive integration of
the native density is also in progress. No integral scientific seal or complete
tune qualification is claimed yet. Raw gradient status remains unqualified and
the reported quadrature error remains unknown.

The [development checkpoint](../audit/full-port-execution-2026-10-31/hedis/NLO-integral-development-v1/result.json)
records completed artifacts. Independent source reviews cover the
[integral adapter](../audit/full-port-execution-2026-10-31/review-hedis-nlo-integrals/result.json)
and [adaptive observer](../audit/full-port-execution-2026-10-31/review-hedis-nlo-integrals/adaptive-observer-source.json).
