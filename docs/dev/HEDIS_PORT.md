# HEDIS LO density and NLO dependency preparation

The bounded HEDIS LO package now covers channel-table construction, stationary
densities, all17 XML coordinates in a continuous16×16 profile, six discrete
value profiles and isolated execution. The numerical profiles and their limits
are separate: no HEDIS integral, NLO implementation, default400-grid profile or
complete high-energy tune is qualified.

The pinned GHE19_00c XML selects `cteq6` member0. Only its metadata and central
member were acquired from `pochoarus/genie_he_data` at commit
`25ea060c7e42c8492c95be69360699fb81d4fcae`, with Git blob and SHA256 verification.
They remain external, ignored local assets. The metadata describes CTEQ6M, while
the HEDIS proceedings describe the LOI PDF as CTEQ6D; that discrepancy is retained.
No similarly named PDF is substituted. See the
[asset/source records](../../audit/full-port-execution-2026-10-31/hedis/source-plan-v1/review.md).

`assets.lhagrid` implements the LHAPDF6.5.4 log-Hermite interpolation mathematics
for a single Q subgrid and in-grid coordinates, with explicitly resolved
ForcePositive and Interpolator metadata. Malformed grids, conflicting metadata,
nonfinite squared-Q axes and unsupported multi-subgrid inputs fail. Outside-grid
queries return NaN instead of an invented extrapolation. PDF evolution and
alpha_s are separate dependencies. Source/table preparation is pure JAX and
does not detach parameter-dependent inputs.

The reader's37,240 knot, adjacent-floating-point and interior values agree with
native to2.02e-15 on the declared scale away from x=1. At the exact zero endpoint,
both native and JAX polynomial evaluation leave cancellation residuals. A separate
64eps coefficient-scale allowance applies only to that verified zero endpoint;
the nonendpoint relative gate remains2e-12. Independent review verified the
endpoint coefficient bound and the two repaired loader defects. The two-point
derivative attempt is preserved as failed because of cubic truncation at high x.
Two five-point stencils remain within each logarithmic interpolation cell; their
maximum scaled discrepancies are3.16e-11 in log(x) and8.37e-13 in log(Q²), against
the unchanged2e-7 gate. Eight analytic/input tests pass. Positivity-branch and
standalone checks passed: four eager/JIT/JVP/VJP cases run without native libraries
or reference reads, and every accepted stencil stays on its center positivity
branch. See the bounded [PDF package seal](LHAGRID_PORT.md).

`models.hedis_lo` keeps all SF-generation XML controls live. It enumerates the
native120 CC/NC, neutrino/antineutrino, proton/neutron channels and preserves
isospin mapping, separate valence subtraction, quark thresholds and rescaling,
the Rho-dependent weak angle, and repeated-addition logarithmic midpoint grids.
The native table interpolator clamps in physical x,Q² and selects the left
interval at exact knots. Raw knot/clamp and branch ties have no global derivative
certificate.

GENIE serializes each generated structure-function value to six significant
digits. The explicit `native_text6` profile implements that discontinuous map;
it uses ordinary rounding derivatives, with no straight-through substitution.
The separate `continuous` profile represents the mathematical expression before
serialization. Local zero derivatives of a quantized table must not be presented
as the physical response of the continuous model. XML derivative qualification
must keep these profiles and their domain statuses distinct.

The ordinary-factory16×16 LO pilot generated all120 tables in a fresh directory
under `genie-diff-scanner/out/hedis-cache`, leaving GENIE read-only. All360 sampled channel
states were kinematically valid;296 had positive density. Fresh JAX construction
matches all92,160 native serialized table cells to2.12e-16 on the declared scale,
and360 SF interpolations to6.12e-16. The continuous-versus-serialized difference
is4.19e-6, explicitly measured rather than hidden in a gradient tolerance.
The native xQ²→xy Jacobian check agrees to2.23e-16 and confirms the base density
measure is dx dQ² despite misleading method names/comments.

Independent source review confirms the compact LO algebra. At Rho=0, the
native isolated angle branch can differ from its Rho→0 limit; the ordinary Rho
partial must be marked undefined or excluded explicitly. A nonzero-Rho profile
is a separate qualification target.

`models.hedis_lo_xsec` implements the native dx dQ² contraction, live propagators,
W support, massive F5 term and target species count. Invalid targets fail before
preparation; the checked component axis preserves scalar/vector totals. The
ordinary native_text6 density comparison covers360 states and agrees to1.12e-15.
At Rho=0 the NC Rho partial is explicitly undefined; raw other derivatives remain
unqualified rather than receiving a global certificate.

The separate continuous observer changes only floating-point output precision
before table reload. At Rho=.03,360 densities agree to1.14e-15. Valence subtraction
can be ill-conditioned:48 of92,160 table cells exceeded the original3e-12 gate,
with raw maximum8.38e-12. That failed comparison is retained. The accepted
comparison adds a separately reviewed64eps positive-sea coefficient allowance
only to valence cells; its maximum budget fraction is0.0167. It is an empirical
floating-point allowance, not a rigorous PDF/libm error bound.

All17 XML coordinates pass two fresh native finite-difference steps, maximum
scaled error1.272e-7 against3e-6. Eleven coordinates were completed before the
XGrid-Min step was corrected to stay positive; the preserved old/new drivers
differ only in this coordinate's perturbation and error scale. The nominal
value and full Jacobian are bit-identical across that continuation. The six
remaining coordinates completed with fresh source identities. All120 channel
tables are rebuilt inside AD; the construction grids remain live.

A separate value matrix covers4,320 channel states across threshold choices0/1/2,
mass terms on/off, all signed lepton flavors, hit proton/neutron, C12 species and
assume-free behavior. The maximum relative discrepancy is1.27e-14. Four isolated
eager/JIT/JVP/VJP cases use explicit PDF inputs without native runtime libraries,
processes or reference reads. Six focused status/domain tests pass.

The [LO seal](../../audit/full-port-execution-2026-10-31/hedis/LO-seal.json) verifies78
native vectors/30,240 rows, current and preserved source identities, every table
hash, runtime/configuration closure, all34 saved derivative checks and isolated
fixture/worker/asset identities. Independent result review is recorded in
[review-hedis-lo-result](../../audit/full-port-execution-2026-10-31/review-hedis-lo-result/REVIEW.md).
Threshold3, moving support, global derivative domains, default400-grid profiles
and tune composition remain open. Two bounded continuous-profile
[finite-bin integrals](HEDIS_LO_INTEGRALS.md) now have their own all17-XML seal.

The NLO dependency work now has the exact HERAPDF1.5 and NNPDF3.1sx central
members plus an isolated APFEL3.1.1 reference build, without changing GENIE.
The optional observer reproduces the LO reference bit-for-bit and has generated
a bounded CSMS native pilot. These are reference prerequisites, not a production
NLO port. The bounded alpha_s and massless coefficient prerequisites are now
[separately sealed](HEDIS_NLO_PRIMITIVES.md). The [multi-subgrid PDF reader](LHAGRID_PORT.md) is also sealed. APFEL convolution
is still in development; [live construction grids and bases](HEDIS_APFEL_GRID.md)
now have separate bounded value/derivative evidence. A frozen coefficient basis
cannot establish full XML closure.

The separately [sealed massless coefficient construction](HEDIS_APFEL_CONVOLUTION.md)
now distinguishes continuous geometric coefficients from the literal unsplit
DGAUSS/binary32 SC profile. It does not qualify an NLO structure function or
cross section.

The [supplied-input APFEL SF algebra](HEDIS_APFEL_STRUCTURE_FUNCTIONS.md)
records rotation, double contraction and joined-accessor checks. Complete NLO
construction and observable qualification remain separate unfinished work.

The [fresh massless NLO graph](HEDIS_NLO_MASSLESS.md) now has a completed
eight-profile literal-table value campaign. Wider domain, derivative and
observable qualification remain unfinished.
