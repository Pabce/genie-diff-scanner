# Fused x-outer DIS integration

`FusedDisXFold` is an opt-in direct numerical representation of the same native
DIS nuclear fold. It evaluates the GRV/BY structure functions once per outer
Bjorken-x node and reuses them across momentum panels. One compiled reverse
pass covers a point/species integral; it replaces the older x-outer path's
staged Jacobian and Python chunk loop. No response surface or fitted surrogate
is introduced. The p-outer and staged x-outer implementations remain references.

## Differentiated contract

The selected `derivative="discrete"` mode differentiates the actual quadrature,
including its x nodes, weights, transformed momentum boundaries and support.
Current topology supplies endpoint identities only. Each evaluation rebuilds
those endpoints from the live vector; topology is never carried to a different
vector. Native spline coefficients and all 300 knots, nuclear histogram
probabilities, the zero-momentum atom and XML PDF-floor queries retain their
full derivatives through shared preparation and the exact chain rule.

A logarithmic momentum coordinate reduces the leading variation of the angular
measure inside each native histogram bin:

```
p(t) = p_low exp(t log(p_high/p_low)),  0 <= t <= 1
 dp = p(t) log(p_high/p_low) dt
```

This cancels the leading 1/p factor without replacing the native density.
Every native momentum-bin edge and every inner spline/support intersection is
retained. A one-node inner rule is explicitly local to this representation;
other quadrature APIs still require at least two nodes. Its accuracy is checked
against independent, higher-order p-outer integration, including all columns and
the whole loss gradient. Intersections selected by `join_stride` and
`histogram_stride` are outer partition hints, not thinned physics tables.

The existing scalar/batched p-outer paths also omit intervals whose upper edge
lies wholly below physical DIS support. Floating-point neighbors are retained
conservatively. These are provable zero contributions, not a small-value cutoff.

## Continuous derivative experiment

The optional `derivative="leibniz"` mode differentiates the physical integral
on fixed physical coordinates, then adds the explicit Wo=Wcut surface term.
Artificial partition-boundary fluxes cancel in the exact integral. Only this
numerical geometry is detached; the physical PDF queries, native join knots
and coefficients, probabilities, normalizations and atom still differentiate.
At fixed momentum, the true cut surface has

```
W_physical^2 = m^2 + (m/M) (Wcut^2 - M^2)
dW_physical/dWcut = m Wcut / (M W_physical)
jump = NRB_scale * native_join(Wcut) - 1
```

Its boundary integral resolves polar support and native momentum bins. A low-cut
check exercises a nonzero flux and agrees with independent p-outer derivatives.
Future moving common/mass/density controls are rejected explicitly; the current
36 XML controls are supported. These guards are part of the contract, not a
claim that all possible future support parameters can be held fixed.

This experiment **is not selected for the production continuation**. The cheap
four-node outer rule agrees closely with the independent fine physical gradient
but fails the existing self-finite-difference threshold in Wcut, BY-A, BY-B and
PDF-Q2min. Its derivative is not precisely the derivative of that coarse
quadrature value. Both successful independent checks and failed self checks are
retained; the acceptance thresholds are not relaxed to promote it.

## Selection and scope

The selected local late-fit configuration uses six outer x nodes, one logarithmic
momentum node per resolved panel, six phi nodes, outer join/histogram hint
strides eight, and normalization order 256. All 36 reviewed G21/EM/C12 XML
controls remain live; three amplitudes are fitted by exact profiling and the
other 33 coordinates by the unchanged Gauss-Newton controller. GENIE's native
KNO constraints and the Wcut compatibility ceiling remain unchanged.

The four-spectrum performance/validation receipts are documented in
[PERFORMANCE_ROUND4.md](PERFORMANCE_ROUND4.md). The CLI selects this path using
`--dis-x-rules`; omitting it preserves the existing generic default. Other tunes,
targets, data or parameter regions need their own qualification. The native PDF
assets and local physics tables are not distributed by this change.

The subsequent [direct x-coordinate contraction](DIS_X_CONTRACTION.md) cancels
the W-change-of-variable factors before AD and reuses the nuclear x-dependent
factor. It preserves this selected quadrature and differentiates the same
finite-mass angular sum. Endpoint sharing is available as a tested experiment,
but remains off by default after full-workload timing showed no gain.
