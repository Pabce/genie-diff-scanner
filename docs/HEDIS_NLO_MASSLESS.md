# Fresh massless HEDIS NLO composition

`models/hedis_nlo_massless.py` implements a developing pure CSMS/ZM-VFNS
structure-function graph. It rebuilds the construction grids and coefficients,
evaluates the named-PDF asset and alpha_s table, selects the active flavors,
performs the equal-scale rotations, assembles component operators, contracts
and joins their subgrids, and applies the public component accessors and GENIE
normalization. Coefficients and weak-charge combinations are not supplied as
frozen caches. The module remains raw and does not certify a full tune.

`at_scale` exposes the thirteen EW controls plus `XGrid-Min`, with explicit
x and Q². `structure_tables` also exposes both Q²-grid endpoints, constructing
the native logarithmic midpoint axes inside the call. PDF tables and metadata,
charm/bottom masses, current, target, neutrino sign, grid topology and numerical
policy are explicit inputs. Grid positions stay live while their static topology
is checked on every call. The CSMS top threshold is bottom mass plus0.1GeV.

The two policies have different numerical meanings:

- `literal_float32` uses native unsplit DGAUSS coefficient construction and
  both binary32 storage assignments before double contraction. The terminal
  coefficient slot uses the observed fresh-process zero state. Gradients are
  explicitly undefined; no straight-through narrowing derivative is supplied.
- `continuous_log` uses the separately validated geometric-log coefficient
  quadrature and double operators. The native component floor remains. Its
  derivatives are raw/unqualified, with explicit exclusions at topology,
  threshold, interpolation, cutoff and Rho-branch boundaries. It is not a
  derivative of the rounded native calculation.

Both policies preserve Q=sqrt(Q²), its round-trip square in APFEL's PDF,
alpha_s and flavor routing, and GENIE's original Q² in the external NC
normalization. The normalization follows component rounding/interpolation/
cutoff; the separately normalized F2 and FL are subtracted to form F1.
Absent PDF flavors are zero only within the supported PDF domain. Required
PDF extrapolation returns `UNSUPPORTED`; malformed controls return
`INVALID_INPUT`, distinct from coefficient-controller `NONCONVERGED`.
A source-reviewed outer guard fixes malformed table endpoint status while
preserving all finite-input numerical arithmetic.

The first completed table campaign covers all eight CC/NC, p/n and neutrino/
antineutrino profiles of the source-identified HERA CSMS8×8 fixture. Its1,536
literal values agree with the saved native GENIE tables within8.43e-10 relative
error. All sixteen controls remain explicit live inputs; this is a nominal
value comparison, not a sixteen-control derivative certificate. Three focused
status/domain tests pass. The original one-profile pilot additionally records
a continuous/native difference up to1.174e-5, retained as a numerical-policy
difference rather than promoted under the literal agreement gate.

`reference/apfel_massless_sf.cxx` provides a direct unchanged APFEL observer
using the same fresh named-PDF initialization. Its eight-profile bridge agrees
with the existing GENIE-produced tables within1.09e-15. Each process records
its explicit input, native output, loaded-image identities and asset hashes.
The v2 observer used an algebraically equivalent weak-angle expression with a
different division order from GENIE. The earlier source-order alignment claim
was incorrect. Its measured bound applies only to those tested profiles. The
original source, documentation and all results are preserved in
`massless-observer-order-erratum-v1`; v3 restores GENIE's successive division
order and uses separate binary paths. The Rho=0 cancellation diagnostic is
unaffected by this correction.

Completed evidence is under
`audit/full-port-execution-2026-10-31/hedis/massless-composition-pilot-v1`,
`massless-status-guard-v1`, `massless-tables-values-v1` and
`massless-native-bridge-v1`. Independent source review and its guard closure
are under `review-hedis-nlo-massless`. Wider threshold/component comparisons,
isolated execution, full XML variations, numerical refinement and continuous
reference derivative checks are still in progress. There is no HEDIS NLO
density, finite-observable or total qualification from these table results.

Massive FONLL/FFNS, nontrivial evolution intervals, PDF extrapolation and
nondefault scale ratios are unfinished separate profiles. APFEL3.1.1 source
identity and GPLv3 attribution are retained in
[the dependency report](HEDIS_NLO_PRIMITIVES.md). The distinct continuous
reference build records its exact patch, rebuilt COMMON declarations and
incremental build receipts; it never replaces the literal reference library.

The [live NLO density composition](HEDIS_NLO_DENSITY.md) now has a separate
360-row nominal comparison. Its raw status and derivative limitations are
independent of the structure-function development evidence above.
