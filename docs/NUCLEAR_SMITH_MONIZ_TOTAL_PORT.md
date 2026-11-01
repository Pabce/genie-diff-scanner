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
All six rules matched their independent native point densities within
5.854e-14, but pure and native total refinement remained as large as
9.486e-5 and 1.970e-4, above the unchanged 3e-7 gate. Those failed numerical
profiles and exact source snapshots remain available.

The endpoint-geometry helper now supplies the additional outer Q² locations
where inner joins enter or leave the transfer interval. Independent polynomial
root checks, all-input finite differences and JVP/VJP tests passed; the
complete-volume/moving-energy and invalid-child regressions also pass after
composition. `endpoint-partitions-v1/source-bridge.json` records the exact
partition-only source change. The fresh `pilot-v2` compares pure orders
8/16/24 with independent native unsplit outer orders 64/128/256 and reuses
the two verified unchanged native 64/16 payloads. Its pure 16→24 value refinement passed, while independent native 128→256
refinement and fine-rule agreement still failed the unchanged 3e-7 gate.

The separate `native-refinement-v1` continuation preserves the original
adapter and binary, increasing only the outer numerical-order guard in a new
observer. Native 512→1024 refinement is 3.233e-8 for νμ and 4.224e-8 for
anti-νμ; agreement with the source-identical pure 24/32 checkpoints is
5.241e-9 and 1.622e-9. Pure 16→24 refinement is 4.559e-11 and 2.341e-10.
Every independent native node agrees within 1.283e-10 under the original
3e-10 point gate. These results qualify values only for C12, E=8 GeV,
SuSA kF table, fixed 96-point momentum projection and the two muon signs.
They do not promote integrated derivatives, general targets/energies, or the
literal owning native adaptive `Integral`. All 42 FF/model partials plus both
selected Fermi cells, removal energy and incident energy remain under separate
integrated refinement and direct/compositional derivative qualification.

The exact-primal occupation derivative repair is independently reviewed in
`review-nuclear-smith-moniz-total-ff-composition/occupation-resolution.json`. It preserves literal native occupation values
while evaluating the same analytic derivative without overflow. The fresh
`derivatives-v3` campaign passed all 46 pure 16→24 gradient refinements, with
maximum scaled difference 8.947e-9. Its first independent native moving-kF
finite difference failed the unchanged 3e-6 gate: the 1024-point unsplit outer
reference gives 4.811e-6 at the first step and 4.810e-6 at the smaller step.
Those failed comparisons and all completed Jacobians are preserved. The separate
`derivative-native-refinement-v1` diagnostic passes both unchanged stencils at
native order 2048: 6.066e-7 and 6.080e-7. The 1024→2048 derivative change is
5.418e-6; it is recorded as reference sensitivity, not a separate 3e-6
convergence certificate. A fresh processing identity explicitly reuses the
four source-identical pure Jacobians and those immutable native receipts while
continuing the other direct coordinates at order 2048. Integrated derivatives
remain unpromoted until that campaign and isolated execution checks complete.
