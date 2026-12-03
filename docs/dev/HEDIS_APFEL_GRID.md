# Live APFEL construction grids

`models.apfel_grid` reproduces the APFEL3.1.1 HEDIS internal-grid requests
(90,3,XGrid-Min), (50,5,0.1) and (40,5,0.8), including default grid locking.
It selects static dimensions on the host and constructs every knot from the
live parameter in JAX. A changed snapping or joining topology returns invalid;
values near a snapping boundary have no ordinary derivative certificate.

The native lock selects the first preceding-grid point at or above the requested
lower limit, then adjusts the interval count to an integer density multiple.
This is not a nearest-point rule using both neighboring sides. At XGrid-Min=1e-6,
the native interval counts are90,56,40 and the joined count is167. A relative
positive shift of5e-5 gives90,45,40 and joined156; the negative shift retains the
first topology. Nominal and adjacent-float values are reproduced but explicitly
lack an ordinary snapping-boundary gradient certificate. The off-boundary
profile XGrid-Min=1.07e-6 supports the checked derivatives.

All2,912 native knots across eight profiles match bit-for-bit. The1,626 internal
and joined logarithmic interpolation weights agree within2.23e-15 scaled error.
Four five-point native derivative comparisons in log(XGrid-Min) and scaled
log(x) agree within4.50e-9. Six tests check live knot derivatives, topology
rejection, invalid input propagation and interpolation identities. Two isolated
eager/JIT/JVP/VJP cases pass without native libraries or reference reads.

The literal recurrence forces the unit endpoint after constructing extended
knots and retains the original logarithmic step. Its endpoint-anchor basis is
therefore not exactly cardinal in floating-point arithmetic. Likewise, irregular
joined-grid stencils can contain large cancelling weights: a saved native
partition sum is1.0000000000038227, versus1.0000000000037943 in the port.
Preserved test failures distinguish these numerical identities from the actual
native comparison gates. Corrected unit tests use explicit step/cancellation
conditioning allowances; these are conservative diagnostics, not rigorous libm
bounds. Production expressions and native value/derivative gates were unchanged.

The [grid seal](../../audit/full-port-execution-2026-10-31/hedis/apfel-grid-seal.json)
anchors17 native interpolation vectors/14,586 rows, all grid profiles, nine
byte-identical native replays with actual image paths/UUIDs and available file
hashes, and the isolated execution. Independent
[final review](../../audit/full-port-execution-2026-10-31/review-apfel-grid-live/final-result/REPORT.md)
closes source, invalid-grid propagation, numerical-test and runtime findings.
The first dynamic-library observer saw separate Fortran COMMON storage and
failed; its source/logs remain preserved. The accepted observer links the
hash-identified unchanged static APFEL archive and checks nonempty native state.

This qualifies grid construction and raw interpolation bases. NLO coefficient
convolutions, single-precision coefficient/operator storage, PDF evolution,
structure functions and cross sections remain separate dependencies. No frozen
coefficient basis or straight-through narrowing derivative is introduced.
