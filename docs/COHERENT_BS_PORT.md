# Non-FM Berger–Sehgal coherent pion work

This work implements `genie::BergerSehgalCOHPiPXSec2015` as a pure JAX point
density and a separate deterministic outer integral. It does not implement
`BergerSehgalFMCOHPiPXSec2015`, Alvarez–Ruso, or claim full coherent/tune closure.
The native reference remains the pinned, read-only GENIE source and runtime.

`coherent_bs.density` returns d²σ/dQ²dy in GeV^-4 per nucleus at stationary
lab energy. Its three continuous XML coordinates are `COH-Ma`, `COH-Ro`, and
`CabibboAngle`. The explicit boolean `COH-UseRSPionXSec` selects nuclear
scaling of the Berger pion–nucleon fit; both settings use that fit. It does
not switch to the original Rein–Sehgal pion table. The false setting uses the
13-row carbon interpolation for Tpi<=1 GeV, with native A exponents, and
switches to the RS-style nuclear response above that boundary. `COH-Ro` is
inactive in the carbon branch, and `CabibboAngle` is inactive for NC.

The native point calculation uses exactly 100 midpoint cells in log(t),
despite the source's comment describing an analytic exponential integral.
The port preserves those cells and the native tmin floor. The CC PCAC
condition is strict Q²>ml² y/(1−y). Native x is reconstructed using the nuclear
target mass: x=Q²/(2 Mtarget E y). The rectangular YLim uses the charged-pion
mass for both currents; the NC threshold, fit and response use the neutral
pion mass as in the owning source.

The pion fit coefficients and carbon arrays are explicit low-level inputs.
The portable JSON fixture records their pinned source identity; production
does not access GENIE, ROOT, or their source/data files. XML controls are
phase-one coordinates; general deformations of the internal fit/table inputs
remain unqualified. Invalid inputs, missing inputs and physical zeros have
distinct statuses. Raw numerical errors are unknown (NaN), and raw general
derivative status is unqualified.

The point pilot covers 240 explicit states: C12/Ar40, CC/NC, all six signed
neutrino flavors, five (E,Q²,y) points, and both response settings. Its largest
relative discrepancy on the 192 positive states is 1.18e-13. Five focused
tests check fit formulas, selected inactive derivatives, missing inputs and
invalid-versus-zero behavior. The three-coordinate, two-step native FD campaign now passes for both response
settings, with maximum scaled discrepancy 1.031e-6 against the unchanged
3e-6 gate. The original 240 states have zero CC tau contributions; a separate
24-point extension adds positive CC ντ/anti-ντ states on C12/Ar40 at
(E,Q²,y)=(5,.4,.1), (10,1,.2), (20,2,.3). All three XML coordinates pass two
native FD steps there, with maximum scaled discrepancy 4.821e-7 and maximum
point relative discrepancy 3.126e-13.

A coarse radius stencil failed before acceptance. Reducing its step by four
twice reduced the error by approximately sixteen each time; the unchanged
point formula and acceptance gate are preserved alongside that failure.
Twelve isolated executions check values, JVPs and VJPs with no native runtime,
including four positive tau cases. The point integrity seal is
`coherent-bs/points-seal-v1/seal.json`; its bounded profiles are qualified,
without implying arbitrary-energy or general geometry derivatives.

The new `coherent_bs_integrals.integral` returns GeV^-2 per nucleus. It adds
the separately consumed `integrator::COH-Q2-max` coordinate. The non-FM native
`COHXSec` branch integrates Q² from epsilon, irrespective of its read
`COH-Q2-min`; its `COH-t-max` is also inactive here. Optional GSL settings are
numerical controls, not physics coordinates. In particular, native BS does
not pass `gsl-max-eval` to the default integrator constructor, so a literal
native adaptive return alone cannot establish convergence.

The deterministic rule uses ν=Ey and dν/E, plus logarithmic Q² panels with
Q² dlog(Q²). Physical support boundaries, the PCAC lower boundary, carbon
knots, the Tpi=1 switch and Berger-fit momentum changes remain live. Exact
duplicate numerical edges share a tangent; no nearby physical cuts are
merged or smoothed. Native Gaussian projection, independent adaptive totals,
outer-rule refinement and all four XML derivatives are still being checked.
The initial 12-rule Gaussian pilot passes both response settings and CC/NC at
E=3 GeV. A fine adaptive check reached one panel's evaluation limit and is
retained as failed evidence despite close values. Continuation increases only
that explicit evaluation budget. A separate checkpoint-only implementation
change reduces reverse-mode scratch from 11.94 GB to 5.72 MB in a compile-only
memory audit; its forward-value/partial bridge is required before promotion.
The default native adaptive total is not promoted by the prototype.

Evidence is under `audit/full-port-execution-2026-10-31/coherent-bs/`:
`points-v1/summary.json`, `tests-v1/result.json`, `points-xml-v1/` (preserved
partial attempt), `points-xml-v2/` (preserved coarse-radius failure), `points-xml-v3/`,
`tau-points-xml-v1/`, `standalone-points-v2/`,
`integral-tests-v1/result.json`, and `integrals-pilot-v1/`. Independent source
reviews are under `review-coherent-bs/`; numerical qualification is separate.

Remaining work includes completing the bounded total qualification, broader energies and
finite bins, geometry/asset derivative domains, the FM model, Alvarez–Ruso,
and composed/tune coverage. No event samples or fitted normalization enter
the comparisons.
