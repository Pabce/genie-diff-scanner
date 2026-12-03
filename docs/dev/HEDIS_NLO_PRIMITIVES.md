# HEDIS NLO numerical prerequisites

Two prerequisites are now bounded and independently checked: the exact HERA/NNPDF
interpolated coupling and the nine massless NLO DIS coefficient pieces. This is
not an NLO structure-function or cross-section qualification. PDF evolution,
coefficient convolutions, mass schemes, live construction grids and the final
conditional NLO/LO contraction remain separate work.

`assets.lhapdf_alphas` resolves hash-identified global, set and member metadata.
The HERA coupling has one subgrid; the NNPDF coupling has three. It preserves
LHAPDF6.5.4's upper-subgrid threshold choice, averaged logarithmic secants,
low-Q power extrapolation, constant high-Q tail and strict absolute-value2
sentinel. Metadata blocks need positive values and at least three distinct knots;
unsupported metadata fails explicitly. Table axes and values remain live in JAX.
The1,054 nominal knot/ULP/interior/tail values agree within2.78e-16. Four native
five-point derivative comparisons are within2.14e-12; three focused tests pass.
Threshold/sentinel ties have no ordinary derivative certificate.

`models.apfel_zm_coefficients` implements the regular, singular and local NLO
pieces for F2, FL and F3 in the alpha_s/(4pi) convention. The rounded native
zeta2=1.644934067 is explicit. These distribution pieces are not standalone
cross-section densities: their plus-distribution convolution is still required.
All2,151 nominal scalar comparisons to unchanged APFEL3.1.1 agree within2.39e-15;
two native five-point derivative comparisons give1.17e-8 and3.37e-10. Two tests
check the regular-piece relation and local/singular boundary derivative.
The strict0<x<1 domain excludes coefficient endpoints.

Three isolated eager/JIT/JVP/VJP cases reproduce supplied native values without
GENIE, ROOT, LHAPDF or APFEL runtime libraries, native processes, external source
reads or reference-artifact reads. The
[prerequisite seal](../../audit/full-port-execution-2026-10-31/hedis/nlo-primitives-seal.json)
verifies27 native vectors,4,117 rows/11,725 scalar outputs, source/library/binary
identities, explicit fixture/worker/asset hashes and the isolated execution.
Independent reviews cover the
[reader contracts](../../audit/full-port-execution-2026-10-31/review-lhapdf-nlo-readers/REPORT.md)
and [coefficient expressions/results](../../audit/full-port-execution-2026-10-31/review-apfel-zm-coefficients/REVIEW.md).

The APFEL3.1.1 source/build remains a separately identified GPLv3 reference
dependency; its source acquisition, attribution and local build are recorded
[here](../../audit/full-port-execution-2026-10-31/hedis/nlo-preparation-v1/apfel-acquisition.json).
The native observer is development-only. Exact external PDF members and metadata
remain local assets, with hashes and acquisition recipes tracked in this repository.

The [NLO PDF subgrid campaign](LHAGRID_PORT.md) is separately sealed:621,388
values, eight derivative checks and six isolated cases. Its HERA x=1 data are nonzero
and retain their literal signs. The earlier CTEQ-specific zero-endpoint assumption
failed before value comparison and is preserved; only an actually zero endpoint
can use the existing coefficient-roundoff allowance. APFEL grid locking also
changes topology as XGrid-Min moves. The source-derived
[grid-lock supplement](../../audit/full-port-execution-2026-10-31/review-hedis-nlo-closure/grid-lock-supplement.md)
is now complemented by the separately [sealed live grid and basis profile](HEDIS_APFEL_GRID.md),
including native perturbations and explicit topology/gradient guards.

The literal APFEL coefficient tables and weak-charge-weighted operator tables
use single-precision storage, despite double-precision evaluation and final
structure-function arrays. The independently verified
[storage supplement](../../audit/full-port-execution-2026-10-31/review-hedis-nlo-closure/coefficient-storage-supplement.md)
records the actual compiler flags and narrowing assignments. Pre-rounding
algebra is not an exact smooth representation of that rounded native map;
ordinary straight-through derivatives through these casts are not acceptable.

The separately [sealed massless coefficient construction](HEDIS_APFEL_CONVOLUTION.md)
now distinguishes continuous geometric coefficients from the literal unsplit
DGAUSS/binary32 SC profile. It does not qualify an NLO structure function or
cross section.
