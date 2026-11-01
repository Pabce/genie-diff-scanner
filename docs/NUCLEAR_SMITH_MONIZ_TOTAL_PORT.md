# Developing Smith–Moniz nuclear total

The complete regular nuclear total is under numerical qualification. Existing
fixed-Q² transfer, momentum projection, equation-defined threshold and regular
finite-box qualifications remain separate. No result here promotes the native
default adaptive `Integral`, its finite-tolerance threshold minimizer, or a
general total gradient.

`nuclear_smith_moniz_total.integral` integrates the unchanged public 2D
Smith–Moniz density in `dQ² dnu`, with the native 96-point momentum projection
by default. The child supplies species count and XML normalization once. The
outer coordinate is logarithmic Q², including its live Jacobian; inner transfer
panels retain native max/min bounds, the occupancy/angular branch joins and the
zero-momentum cusp. Ordinary below-threshold zeros require valid model inputs.
Malformed children remain invalid, signed/unqualified children remain
unqualified, and raw numerical errors are unavailable.

The scalar scope requires positive regular endothermic nuclear inputs with
`A>=4`, positive kF and lepton mass, and positive effective bound-nucleon
invariant. Exact root tangencies, physical constraint coincidences, native
fallback/optimizer behavior and light/free nuclear branches are outside the
ordinary derivative contract. Raw gradients remain unqualified.

The developing native observer calls the linked public 2D `XSec` at independent
Newton–Gauss nodes and uses the actual native Q²/transfer utility. It exports
resolved masses, residual mass, binding energy, Fermi table, species count,
registry and every node/weight/value. Its unsplit outer log-Q² rule is a
separate numerical reference requiring refinement. Mode zero exposes the
literal owning native `Integral` only as a diagnostic; current pilots use mode
one and make no owning-integrator equivalence claim.

The first pilot is preserved under
`audit/full-port-execution-2026-10-31/nuclear-smith-moniz-total/pilot-v1`.
Native-node agreement and integrated convergence are tested separately.
The developing endpoint-geometry helper supplies the additional outer Q²
locations where inner joins enter or leave the transfer interval. Its
independent polynomial/implicit-derivative tests and source review are
dependencies for a subsequent refined total profile; the active initial pilot
does not consume that helper.
