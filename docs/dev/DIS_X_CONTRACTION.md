# Direct x-coordinate DIS contraction

The selected fused DIS fold now contracts the angular density directly in
Bjorken x. This is an algebraic change at identical quadrature, with ordinary
JAX differentiation throughout. It preserves finite electron mass, the native
azimuth nodes and lower limit, positivity clipping, the full moving partition,
all 300 native spline knots and the nuclear histogram/atom measure.

## Cancellation before differentiation

At fixed nuclear momentum p, with bound mass m and free-nucleon mass M,

```
nu = Q2/(2*m*x)
W^2 = m^2 + Q2*(1/x - 1)
dW/dx = -Q2/(2*W*x^2)
```

The previous kernel first constructed W, then recovered x and nu in the
W-coordinate angular density, and multiplied by the x-change-of-variable
Jacobian. The factor proportional to W cancels that Jacobian. The reduced
coefficient outside the angular sum is

```
3 * alpha^2 * pi * k_final * DIS_scale * GeV2_to_nb
------------------------------------------------
2 * sin(thetaW)^4 * M * (Q2)^2 * q3
```

The remaining integral is `m^2 * angular_sum * suppression * dp/p * dx/x`,
including native histogram probabilities. For the logarithmic momentum rule,
`dp/p = log(p_high/p_low) dt` exactly. This removes another factor and reciprocal
inside AD. The endpoints themselves are still live.

The live nuclear modification depends on x only and now multiplies the three
structure functions once per outer x node. The angular contraction evaluates
its quadratic polynomial in inverse energy directly, with native `maximum(0)`
clipping, rather than constructing three separate energy-moment arrays.
JAX's half derivative at an exactly zero maximum is retained. No massless-electron
limit, modified angle rule, learned response or hand-written physics gradient
is introduced. The W-coordinate contraction remains an independent optional
reference (`contraction="w"`).

## Endpoint-sharing experiment

`compact_endpoints=True` optionally maps fixed histogram edges and repeated
moving endpoint identities to a smaller array of reconstructed roots. Current
endpoint identities and adjacent repeated uses are rebuilt at every vector;
JAX gathers sum all corresponding cotangents. A linear run encoding replaced
an initially more expensive host sort. The endpoint experiment agrees with the
unshared graph to roundoff and has all-column regressions, but adds enough host
work to be slightly slower on this full dataset. It remains **off by default**
and is not used in the selected continuation.

## Evidence and scope

[PERFORMANCE_ROUND5.md](PERFORMANCE_ROUND5.md) records fresh matched timings,
full-250 value/all-36-column equivalence, a matched Gauss-Newton continuation,
independent quadrature/gradient checks and native comparisons. The existing
0.02 component/column, 5% whole-gradient and 0.002 self-FD gates are unchanged,
as is the native Wcut/KNO compatibility policy. These are local G21/EM/C12
results; broader datasets, targets and tunes still require qualification.
