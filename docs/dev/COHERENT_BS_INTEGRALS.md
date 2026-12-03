# Non-FM Berger–Sehgal coherent totals

The bounded `coherent_bs_integrals.integral` profiles are qualified for
stationary νμ on C12 at E=3 GeV, CC and NC, with both pion-response selectors.
They integrate the native non-FM density, including its fixed 100 logarithmic
t midpoint cells. Results are GeV^-2 per nucleus, not bin averages.

| Pion response | CC total | NC total |
| --- | ---: | ---: |
| Carbon interpolation below Tpi=1, RS-style above | 5.4254227833422305e-12 | 2.9973787206290423e-12 |
| RS-style throughout | 1.0645066903976725e-11 | 5.707219704828292e-12 |

All four continuous consumers remain live: `COH-Ma`, `COH-Ro`,
`CabibboAngle`, and `integrator::COH-Q2-max`. The last is independently
consumed by COHXSec. Fresh native readbacks confirm that its `COH-Q2-min`
and `COH-t-max` reads are inactive in this non-FM branch. The pion-response
boolean and GSL settings are discrete/numerical controls, not continuous
physics coordinates. These direct configurations do not qualify a whole tune.

The deterministic rule uses nu=Ey with dnu/E and logarithmic Q² panels with
Q² dlog(Q²). Physical support, the CC PCAC boundary, carbon interpolation
knots, the Tpi=1 switch and Berger-fit momentum changes are explicit live
panel boundaries. Exact duplicate numerical edges share a tangent; nearby
physical boundaries are neither merged nor smoothed.

The final outer order is 20 in each coordinate. Refining 12→20 across four
profiles changes values by at most 4.465e-8 and scaled XML partials by at most
2.398e-7, below the fixed 2e-6 and 2e-5 gates. All 32 scalar native FD checks
(four consumers, two step sizes, four profiles) pass, with maximum scaled
error 9.963e-8. Fresh native densities evaluated on the same quadrature nodes
agree near floating-point precision.

A separately identified native adaptive observer integrates the same
rectangle with explicit physical/numerical panels. Both tolerances, 1e-5 and
1e-7, pass status and per-panel evaluation-budget checks with the final
requested budget of 1,600,000. Fine native totals differ from the pure rule
by at most 1.424e-10. An earlier 400,000-budget run reached one panel's
limit and remains failed evidence despite close values. Neither an adaptive
status nor empirical refinement is a rigorous error bound. The literal
native default BS COHXSec path does not pass its configured maximum-evaluation
read to the integrator constructor and is not promoted as a convergence
certificate.

The sole rematerialization change wraps the scalar quadrature ordinate with
`jax.checkpoint`. All 12 complete value/forward-partial/native records are
bit-identical to the archived pre-change source. Compiler temporary-allocation
estimates decreased from 11,935,387,720 to 5,716,488 bytes; these are compile
estimates, not measured resident-memory peaks. Four focused tests and four
isolated total/JVP/VJP cases pass with no GENIE/ROOT environment, imports,
loaded images or reference-file reads. Pion fit/table inputs are explicit
portable assets.

The final evidence is `coherent-bs/integrals-seal-v1/seal.json`, with
`integrals-pilot-v2/`, `integrals-xml-v2/`, `checkpoint-bridge-v1/`, and
`standalone-integrals-v1/`. Independent source and rematerialization reviews
are under `review-coherent-bs/`. Raw numerical error remains NaN and raw
arbitrary-geometry derivative status remains unqualified; acceptance belongs
to these explicit receipts. Arbitrary energies/flavors/targets/bins,
fit/table derivatives, FM totals, Alvarez–Ruso and full coherent/tune
composition remain open.
