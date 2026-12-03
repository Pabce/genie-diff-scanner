# APFEL supplied-input structure-function algebra

`models/apfel_structure_functions.py` provides the physical/evolution PDF
rotations, double operator contraction, three-subgrid joining and public
component accessors for the fresh equal-scale QCD path. These are bounded
numerical helpers. Their supplied PDFs, operators and joined SF arrays do
not constitute a generated HEDIS NLO structure function or cross section.

The physical flavor axis is PDG −6 through6, with index0 representing the
gluon. The evolution axis contains photon, singlet, gluon, valence and the
ten nonsinglet generators. The native equal-scale chain performs all three
physical→evolution→physical→evolution rotations. The inverse uses the literal
integer matrix divided by120 and its sequential summation order.

Contraction consumes first-row operators `[N,4,14,3]` and evolution PDFs
`[N,14]`, including the physical x=1 knot and explicit terminal coefficient
slot. The accumulation loops over displacement, then PDF basis, in double
precision. Coefficient and operator storage choices belong to their separate
construction layers; this helper neither rounds nor silently selects them.

The four components are interpolated separately using the native joined
fifth-degree basis. Each component is set to zero when its absolute value
is at most1e-14; public totals then sum those four values. There is no second
floor on the sum. The native1e-10 domain overshoot clamp is retained. Invalid
inputs or nonfinite output are rejected; exact interpolation knots, clamp
boundaries and cutoff ties do not receive a smooth-gradient flag.

The rotation campaign covers42 nominal vectors, including basis vectors
and cancellation cases:1,722 nominal scalar outputs match native numerical
values exactly. Thirteen input coordinates pass26 two-step derivative checks,
with maximum scaled difference6.29e-12. Four supplied binary32 operator/PDF
profiles give240 exact numerical native contraction values; all65 PDF inputs
pass130 two-step checks, with maximum7.03e-12. The later status repair has an
AST proof that only finite-output and knot-boundary guards changed.

The accessor campaign uses two off-tie locked-grid profiles and both ordinary
and tiny signed SF tables. It checks component zeros, public totals, knots,
interior points and the permitted endpoint overshoot. Eight five-point
geometry derivative checks pass the unchanged2e-7 gate; the maximum is
1.12e-7. The original finer grid-input stencil missed that gate and remains
preserved. The accepted wider stencils explicitly retain every interpolation
cell and also pass independent pure-stencil truncation/roundoff checks. No
kernel or acceptance-limit change was used to replace the failed attempt.

Five focused tests and six isolated execution cases pass. The isolated
workers compare native fixtures, stored qualified AD columns, JVP/VJP and
adjoint duality while rejecting native imports, processes, libraries and
reference-tree reads. The algebra cases took1.33s and the accessor cases
12.87s in their recorded cold processes; these are execution checks, not a
production throughput claim.

The evidence seal is
`audit/full-port-execution-2026-10-31/hedis/apfel-structure-functions-seal.json`;
its standard-library/NumPy verifier recomputes hashes and fixture provenance
without rerunning native or JAX science. Source and result reviews, preserved
failures and source snapshots are linked by that seal. Three-subgrid joining
has source/structural coverage here; generated whole-grid/native joining and
all live construction controls belong to the separate composition campaign.

The APFEL3.1.1 source identity, GPLv3 attribution and exact contraction
derivation are recorded in [NLO primitives](HEDIS_NLO_PRIMITIVES.md) and
`audit/full-port-execution-2026-10-31/review-hedis-nlo-contraction/CONTRACTION.md`.
The [coefficient construction](HEDIS_APFEL_CONVOLUTION.md) and
[component operators](APFEL_ZM_OPERATORS.md) retain their own independent
value, derivative and storage scopes. Massive FONLL/FFNS and full HEDIS
NLO observables remain unfinished.
