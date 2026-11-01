# Regular Smith–Moniz finite Q² bin

`nuclear_smith_moniz_integrals.integral` integrates the native two-dimensional
Smith–Moniz density over a finite Q² interval and its complete Fermi transfer
interval. The result is in GeV⁻² per nucleus. This is a conservative supported
bin profile, not the owning native adaptive `Integral` or a whole-process total.

The explicit geometry certificate requires positive finite physical masses,
kF, energy and lower Q², nonnegative removal energy, positive effective energy
and bound-nucleon invariant. Across the entire requested interval it proves
that the Fermi lower transfer bound dominates the nuclear bound, the Fermi
upper bound stays below the lepton bound, the initial-state occupancy floor is
inactive, and the shifted momentum-transfer denominator remains positive.
This uses convexity/concavity and endpoint bounds; accepted quadrature nodes
alone do not certify the box. Unsupported nonempty boxes return UNQUALIFIED
and NaN. Malformed input returns INVALID_INPUT. A finite empty bin is a
physical zero only after active model-input validation.

The integration uses log Q², retaining its Q² Jacobian, followed by transfer
energy and the native momentum density. Each transfer interval is split at the
live point where its minimum initial momentum reaches zero. Artificial absent
cuts share the lower endpoint tangent. The underlying momentum projection uses
the actual native species count and QEL-CC-XSecScale once. Physical hit masses,
mean tensor mass and nuclear/residual masses retain their separate roles.

The bounded profile is C12 at 8 GeV, Q² in [0.3, 0.6] GeV², all six charged-current
neutrino/antineutrino flavors, SuSA Fermi table without parametrization,
BBA07 vector and Dipole axial form factors. Native selected kF and removal
energy, child algorithms and XML values are exported and checked. The
independent observer integrates the linked public native Q²/transfer density
with separate Gaussian construction; it also records every native node.
The nominal value pilot compares orders 8 and 12 in Q²/transfer with native
96-point momentum projection. The largest same-rule integral disagreement is
6.13e-16 and native node disagreement is 2.35e-13.

The numerical qualification separately checks all 42 form-factor/model XML
controls, proton and neutron Fermi table cells, the C12 removal offset, beam
energy and both Q² bounds. All 48 coordinates have two independent native
finite-difference steps. Pure rules 8/8/96, 12/12/96 and 12/12/192 test value and
all-gradient refinement. The immutable results and gates are in
`nuclear-smith-moniz-integrals/xml-v1`; the package seal records the final
accepted source and runtime identities. The isolated proof evaluates all six
flavors and all 48 JVP/VJP coordinates without native libraries or input files.

The raw API deliberately reports numerical errors as unavailable and successful
gradients as UNQUALIFIED. Numerical acceptance applies to the recorded profile,
not arbitrary user-selected quadrature. Exact support/occupancy/endpoint ties,
other Fermi selectors, other targets, outgoing-lepton bins, full totals and the
native minimizer/adaptive-integrator numerical profile remain separate work.
The independently sealed regular threshold and Q² geometry services do not
implicitly extend this bin's supported domain.
