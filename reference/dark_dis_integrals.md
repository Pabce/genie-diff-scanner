# Finite ordinary dark-DIS reference protocol

The finite-bin campaign deliberately uses the existing unchanged
`dark_dis_checked.cxx` observer and its identity-locked checked executable.
It calls native `QPMDMDISPXSec::XSec(state,kPSxyfE)` without process or kinematic
skip bits, with ordinary BY/BYPDF and actual Aivazis process-vetoed charm.
There is no modified native child or instrumented replacement physics kernel.

The new Python campaign supplies fresh quadrature nodes for each parameter
vector, runs the native density observer in a fresh configuration process, and
contracts its actual scalar densities with saved `dx dy` weights. These finite
projections are selected-hit contributions per C12 nucleus, not summed p+n
totals. They are separate from native `DMDISXSec::Integrate` and do not claim its
owning total semantics. Native and standalone projections share the declared
numerical quadrature geometry; the native density and registry readback remain
independent. Separate simultaneous q/x refinement bounds their residual rule
dependence at the two stated profiles.

At fixed energy and hit mass,

    Q² = 2 M E x y
    W² = M² + Q²(1/x - 1)
    dx dy = dx dQ²/(2 M E x).

The `*-nodes.npz` files retain every nonzero quadrature weight and its x/y node.
Per-vector JSON records bind these files to parameter vector, bounds, both
orders, complete processing/native identities and the actual native cache key.
Native cache receipts bind their full request, compressed output payload,
command, XML precedence and loaded images. This allows independent NumPy-only
readback to reconstruct values and native finite differences without executing
the JAX geometry or native runtime again. Padded zero-width quadrature nodes
are counted but never sent as native requests.

No native sources, libraries, assets, PDF interpolation topology or accepted
density receipts are altered by this finite-integral campaign.
