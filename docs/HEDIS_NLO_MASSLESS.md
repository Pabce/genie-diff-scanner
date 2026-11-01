# Live massless HEDIS NLO structure functions

`models/hedis_nlo_massless.py` rebuilds the CSMS/ZM-VFNS construction grids and
coefficients, evaluates the named PDF and alpha_s assets, selects active flavors,
performs the equal-scale PDF rotations, builds and contracts component operators,
joins the subgrids, applies component cutoffs and forms GENIE's public structure
functions. No coupling-dependent coefficient basis is frozen outside the call.
The raw API retains conservative status flags; the bounded evidence below does
not qualify arbitrary profiles or a complete tune.

`at_scale` exposes thirteen EW controls and `XGrid-Min`; `structure_tables` also
exposes both Q²-grid endpoints and constructs the native logarithmic midpoint
axes inside differentiation. The PDF assets, charm/bottom masses, current,
target, sign, grid topology and numerical policy are explicit. CSMS sets the
top threshold to the bottom mass plus0.1GeV. Q=sqrt(Q²) and APFEL's round-trip
square remain distinct from GENIE's original Q² in the external normalization.

Two numerical policies are preserved:

- `literal_float32` uses the native unsplit DGAUSS coefficient construction,
  binary32 coefficient/operator storage and the observed fresh-process zero
  terminal slot. Its gradients are explicitly undefined. No straight-through
  narrowing derivative is supplied.
- `continuous_log` uses the separately validated geometric-log quadrature and
  double operators. Its reference is a distinct APFEL build with double SC/Op
  storage and five NLO coefficient calls split at knots at tolerance1e-9.
  It is not a derivative of the rounded native calculation.

The literal8×8 HERA fixture covers all eight CC/NC, p/n and neutrino/antineutrino
profiles:1,536 public values agree with original native GENIE tables within
8.43e-10. The continuous4×8 fixture covers CC/NC proton-neutrino profiles at the
explicit parameters in `continuous-composition-pilot-v2/parameters.json`.
All sixteen represented XML coordinates pass two native stencil steps;
maximum scaled error is1.473e-6 under the declared2e-5 gate. Refinement from
64 to128 coefficient nodes gives maximum value change3.785e-12 and scaled
Jacobian change4.441e-7. Locally zero columns remain represented.

The corrected v3 direct observer reproduces512 nominal native table values
exactly numerically. Its earlier v2 observer used an algebraically equivalent
weak-angle expression with a different division order; the former source-order
alignment claim was incorrect. Original source, binaries, documentation and
results are retained under `massless-observer-order-erratum-v1`. The wider
16-profile v2-observer matrix is diagnostic: public values pass their original
gate, but four Rho=0 NC internal-component comparisons remain failed. The
independent stage diagnostic traces the tiny heavy-F3 differences to PDF
interpolation roundoff amplified by cancellation. That does not change the
internal-component gate or qualify a new cancellation policy.

Three focused tests and ten isolated SF execution cases pass. Independent
source, observer-bridge and saved-result reviews are retained. The combined
bounded SF/density seal is `hedis/massless-nlo-seal-v1/seal.json` under the
full-port audit. It verifies12,133 current source/runtime/evidence files,
including actual native archives and generated table manifests. The earlier
32→64 grid-derivative refinement failure and all component failures are kept.

Required PDF extrapolation returns `UNSUPPORTED`; malformed controls return
`INVALID_INPUT`, distinct from numerical `NONCONVERGED`. Cutoff, topology,
threshold and Rho-branch derivative exclusions remain explicit. Massive
FONLL/FFNS, nontrivial evolution intervals and nondefault scale ratios remain
separate unfinished work. See [the dependency report](HEDIS_NLO_PRIMITIVES.md)
for pinned APFEL source identity and GPLv3 attribution, and
[the density report](HEDIS_NLO_DENSITY.md) for the composed channel observable.
