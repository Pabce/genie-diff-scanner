# Native 2D spectral-function measure

`models.nuclear_spectral` implements GENIE's 2D Benhar `SpectralFunc` for exact
C12 and Fe56 targets. It loads the externally supplied, hash-locked tables and
ROOT 6.40.00 triangle connectivity, evaluates native `Prob(p,w)`, and exposes a
normalized joint momentum/removal-energy quadrature with positive weights.
This state measure is available to a future nuclear fold; no complete folded
cross section or tune closure is claimed.

The source is `Physics/NuclearState/SpectralFunc.cxx` at GENIE
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, credited to the GENIE Collaboration
and Costas Andreopoulos. The [existing attribution and local-use scope](GENERAL_NUCLEAR_PORT.md)
applies. Raw table contents remain outside the package. The exported JSON stores
numerical connectivity, not the input data coefficients.

## Native model and assets

The source loads 40 momentum by 80 removal-energy rows from
`benhar-sf-12c.data` or `benhar-sf-56fe.data`. Before interpolation, it converts
both coordinates from MeV to GeV and multiplies the third column by momentum
in GeV squared. The port preserves that order and numerical convention.
Native `Prob` is this raw interpolated weight; its absolute normalization is
not a normalized probability density.

ROOT uses piecewise linear Delaunay interpolation. The exact native diagonals
are model assets for this numerical profile, and are independently exported
from the linked native graph. Replacing them with bilinear interpolation or a
different triangulation would change the model. The strict reader checks both
table and connectivity hashes, grid order, target, ROOT version and dimensions.
Missing or changed assets fail explicitly. Target routing is exact isotope,
not the by-Z approximation used by the distinct `SpectralFunc1d` class.

The native generation algorithm proposes momentum and removal energy uniformly
on the rectangular grid hull, and accepts against 1.1 times the largest graph
vertex. Linear interpolation inside a triangle is a convex combination of its
vertices, so this ceiling is valid everywhere. The normalized joint measure
therefore equals the native generated-state distribution conditional on
successful sampling. This argument does not apply to the separately audited
SF1d scanned envelope. Native momentum direction is isotropic and independent
of the joint magnitude/removal pair.

`joint_rule` uses a positive Duffy transform on every native triangle.
`moments` returns `[1,p,w,p²,w²,p*w]`; all moments except normalization use GeV
powers. Three-point Gauss rules in each transformed coordinate integrate these
polynomial moments exactly up to floating-point arithmetic; order five provides
an independent numerical check. Downstream nonpolynomial/cut integrands still
need their own numerical assessment and moving-boundary treatment.

There are no active XML-continuous controls in `SpectralFunc`'s joint measure.
Its inherited FermiMomentumTable service is not consumed by this probability
or sampling method; other algorithms can consume that service. The external
table's microscopic production parameters belong to phase two. Table values
remain explicit numerical inputs, but no microscopic-parameter qualification
is claimed. Transfer-coordinate AD is piecewise affine, with undefined two-sided
slopes at triangle edges; coordinate self-FD checks do not stand in for XML
parameter validation.

## Independent native evidence

[Qualification](../../audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1/summary.json)
checks 6,178 native points per target, covering both triangle interiors in every
grid cell plus hull boundaries and exterior zeros. It also integrates the actual
linked native `Prob` over 6,162 triangles with independent C++ quadrature.
Native configuration, source, headers, binary/build, external data, and actual
loaded library identities are recorded. Production evaluation imports no native
GENIE or ROOT code.

The maximum raw-weight discrepancy is 3.42e-24 against a 1e-21 absolute budget.
The largest normalized-moment discrepancy is 2.17e-15, with a 2e-12 relative plus
1e-14 absolute budget. Raw normalizations are 4.77850558816055e-13 (C12) and
2.067505583584104e-12 (Fe56), in the native table convention. No fitted correction
is applied. The nonzero p/removal covariance is retained; the distribution is
not replaced by independent marginal distributions or a mean removal energy.

```sh
.venv/bin/python scripts/build_nuclear_spectral_reference.py
.venv/bin/python scripts/validate_nuclear_spectral.py --output out/spectral-check
GENIE=/unavailable .venv/bin/python scripts/example_spectral_measure.py \
  --asset /path/to/benhar-sf-12c.data \
  --connectivity audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1/topology-12.json \
  --a 12 --z 6 --momentum .2 --removal .04
```

The remaining P12 work includes SF1d's exact spline wrapper and its separate
sampler-envelope disposition, NuclearModelMap routing, and nuclear folds.

[Six focused tests](../../audit/full-port-execution-2026-10-31/nuclear-spectral/focused-tests.log)
pass. The [standalone example receipt](../../audit/full-port-execution-2026-10-31/nuclear-spectral/standalone-example.receipt.json)
records evaluation with GENIE and ROOTSYS set to unavailable paths, using only
the explicitly supplied data and connectivity files. A bounded
[timing receipt](../../audit/full-port-execution-2026-10-31/nuclear-spectral/timing.json)
records .040 s cold and .00020 s warm for six fixed-asset polynomial moments;
this is not a folded cross-section benchmark or an active-parameter Jacobian.
