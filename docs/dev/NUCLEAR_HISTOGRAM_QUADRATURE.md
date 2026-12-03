# Gaussian quadrature of the native histogram measure

`nuclear_histogram_quadrature` constructs a small live quadrature rule for the
exact finite uniform-bin nuclear measure. The native histogram remains the
physics model. A finite Gaussian rule approximates a general integrand; it is
not a replacement probability law or a fitted density. A downstream nuclear
cross-section fold must independently assess its convergence.

`uniform_bins(low, high, masses, order=n)` preserves the sum of the supplied
masses, including a nonunit sum. It first integrates each bin with an n-point
Legendre rule. Those points reproduce the exact bin moments through degree
2n−1. An n-step Stieltjes recurrence constructs the Jacobi matrix; its
eigenvalues and squared first eigenvector components yield the final n nodes
and weights. This final rule therefore preserves those polynomial moments in
exact arithmetic. Scaling to the occupied support improves conditioning.
Endpoints, masses, recurrence coefficients, eigenvalues and weights remain
live under forward and reverse AD. No cached parameter-dependent rule is
detached. Invalid or negative measures return invalid NaN nodes and weights;
positive mass in a zero-width bin is not turned into an atom.

`histogram_rule` consumes an existing LocalFGM or Bodek–Ritchie histogram.
`local_rule` additionally retains the native deterministic removal-energy
correlation. With ForcePositiveErmv it clips and normalizes at the specified
radius before constructing the Gaussian rule. Removal energy is then evaluated
at every live momentum node. This preserves the per-radius conditioning rule;
it does not reweight the radial measure. Radius and momentum-direction
integration are separate work.

The [qualified campaign](../../audit/full-port-execution-2026-10-31/nuclear-histogram-quadrature/qualified-v2/summary.json)
reuses 75 source/runtime-locked native histogram exports, including He4, C12,
O16, Ar40, Fe56 and Pb208, both species, LocalFGM and Bodek–Ritchie, core-only
and rounded-endpoint cases, and positive-removal configurations. Orders 8, 16
and 32 reproduce the corresponding polynomial moments through degree 15, 31
and 63 with maximum absolute error 1.45e-15 in p/pmax coordinates.

Independent per-native-bin NumPy quadrature at orders 32 and 64 checks six
smooth projections: p, p², exp(−p), cos(3p), removal energy, and p² times removal
energy. The positive-removal boundary is independently found by bisection.
The maximum fine-rule discrepancy is 8.89e-16; the largest 16→32 Gaussian
refinement change is 1.78e-15. These are projection-specific errors, not error
bounds for a cross section.

Four LocalFGM controls (pmax, cutoff, SRC fraction and removal offset) and
three Bodek–Ritchie histogram controls (pmax, cutoff and table kF) have two-step
finite-difference checks against the native bin exports: 14 comparisons,
maximum scaled discrepancy 4.21e-10. LocalFGM checks include live
positive-removal conditioning. Forward/reverse agreement and order16→32
derivative refinement also pass. Table kF belongs to the declared explicit
SuSA-table override profile, not an invented scalar model registry entry.

The [seal](../../audit/full-port-execution-2026-10-31/nuclear-histogram-quadrature/qualified-v2/seal.json)
binds the exact implementation and evidence. The first AD pilot exposed a
compiled endpoint-subtraction defect in the shared positive-removal helper;
that failure is retained and the separately sealed
[barrier repair](GENERAL_NUCLEAR_PORT.md#positive-removal-clipping-under-compiled-ad)
preserves the intended native measure. Native histogram fill/lookup,
integer-bin-count boundaries and endpoint-carrying pmax derivative restrictions
remain unchanged. Moving-radius derivatives still require the exact radial
shell partition. This slice does not qualify a nuclear-state-averaged QE
total, a tune, or the event sampler.
