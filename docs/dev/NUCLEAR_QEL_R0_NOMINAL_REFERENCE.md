# Nominal nuclear QE radius boundary reference

For the retained C12 nu_mu E=0.8 GeV LocalFGM fixture at R0=1.4 fm, the
source-derived continuous-functional derivative has a checked native reference:

`dI/dR0 = C [S(L) - I]`, with `C = (L/R0) L^2 Density(L) / Z(L)`.

The native-composed result is 6.68314365677814e-22 GeV^-2 per nucleus per fm.
The pure composition with the refined r8/p64 expectation is
6.68314242102785e-22, differing by 1.84906e-7 relative, below the 3e-7 reference
comparison gate. The conditional endpoint uses p64/c16/q32/phi24 and agrees
with the native endpoint to 2.872e-12 relative. Exactly one new native endpoint
request was needed; the accepted native expectation and saved pure endpoints
were reused. The independent readback reconstructs the endpoint from its 64
momentum contributions and derives the radial coefficient analytically.

This reference does not qualify literal finite-Gaussian-rule AD. The saved r4
derivative still has the wrong sign, and the r8 derivative differs from its
continuous boundary value by 9.39709e-5 relative. No production operator or
custom JVP was changed, and no native owning `Integral` finite difference,
generic nuclear-gradient or full-tune qualification is claimed.

The native measure exporter computes `3*R0*pow(A,1/3)` and gives
L=9.615599637447986 fm. The saved source-order export computes
`3*(R0*pow(A,1/3))` and gives 9.615599637447987 fm. Both exact binary64 radii
and their saved pure endpoints are retained. Their combined coefficient and
endpoint sensitivity is 9.912e-15 relative in this reference; this is a
numerical diagnostic, not a rigorous bound or a claim about the literal
VertexGenerator internal byte representation.

The original interrupted bookkeeping attempts remain intact. Recovery corrected
canonical JSON request hashing and a manifest path conversion, with no repeated
native or pure calculation. The independent root summation uses `math.fsum`;
its final binary64 rounding difference from the saved sequential native sum is
explicitly retained.

Evidence: [root acceptance](../../audit/continuous-campaign-2026-11-02/radial-r0-nominal-review/acceptance.json),
[independent readback](../../audit/continuous-campaign-2026-11-02/radial-r0-nominal-review/nominal-result.json),
[geometry contract](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/r0-nominal-boundary-reference-v1/candidate-with-geometry-contract.json).
