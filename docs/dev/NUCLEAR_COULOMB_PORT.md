# Nieves Coulomb potential dependency

`models/nuclear_coulomb.py` implements the nuclear potential in
`NievesQELCCPXSec::vcr`, in GeV. It does not yet provide the full Nieves
cross section, RPA tensor, lepton energy correction or corrected transfer.
The pinned source is GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.

For a nuclear target, the native spherical integral uses `Z*rho(r)` once.
Writing the clamped observation radius as R and the upper limit as L, its
two contributions are `R² integral_0^1 rho(R*u)*u² du` and
`integral_R^L rho(r)*r dr`. The transformation gives the exact finite center
limit without a regulator. The multiplier is `-4*pi*alpha*hbarc*CoulombScale`.
The existing source-locked NuclearUtils density service supplies rho.

`RmaxMode=VertexGenerator` uses `L=3*NUCL-R0*A^(1/3)`; the Nieves mode uses
`A^.35+9.25*.54` for A>20 and `sqrt(20)*1.75` otherwise. These cutoff
constants differ deliberately from some target-specific density constants.
All endpoints remain live in autodiff. The observation radius is clamped at
L exactly as in native code. Values at equality are defined; ordinary
derivatives there carry `UNDEFINED_DERIVATIVE`.

The API supports nuclear `Target` objects and finite nonnegative radius,
positive finite alpha/hbarc and a positive finite active upper limit.
Finite signed CoulombScale values are preserved; zero scale does not imply
that its scale derivative vanishes. R0 is not consumed by the raw potential
in Nieves mode, even if its supplied value is malformed. The current native
observer deliberately uses only positive finite R0 fixtures in both modes;
it does not qualify arbitrary full-model configuration validity. The native
free-target zero branch is outside this nuclear dependency API.

Raw fixed quadrature reports unavailable errors (`NaN`) and unqualified
gradients. A saved numerical qualification does not convert every arbitrary
caller-supplied quadrature into an accepted result.

The development-only native observer accesses the existing linked `vcr`
method using a narrowly scoped header access modifier. It does not alter GENIE
source, object layout or runtime libraries. It also integrates the public
native `NievesQELvcrIntegrand` on two separate intervals with tighter adaptive
rules. Direct native vcr keeps its original absolute tolerance 1 and relative
tolerance 1e-4; any discrepancy is recorded separately from the converged
native-integrand projection.

Initial analytic tests cover a Gaussian charge primitive, Gauss-law radius
derivative, the live outer cutoff derivative, center/exterior behavior,
malformed active inputs and the zero-scale derivative. The first test harness
omitted enabling x64 and failed before evaluating physics; that receipt and
test source are preserved under `nuclear-coulomb/preflight-v1`.

Independent source review is recorded in
[`review-nuclear-coulomb/source-review.json`](../../audit/full-port-execution-2026-10-31/review-nuclear-coulomb/source-review.json).
The [bounded qualification](../../audit/full-port-execution-2026-10-31/nuclear-coulomb/qualification-v2/summary.json)
passes 75 value fixtures over He4, C12, Ar40, Fe56 and Pb208, including center,
interior, exterior and exact-clamp points. The three configurations are
VertexGenerator R0=.7 and 1.4, and Nieves R0=.7. All exposed numeric inputs
(R0, scale, alpha and hbarc) were differentiated and refined; the two XML
controls NUCL-R0 and CoulombScale each have two independent native
finite-difference steps in every profile. R0 is natively inactive in Nieves
mode; its derivative is exactly zero there.

The maximum value difference from the refined native projection is
5.669e-15 relative. The 128→256 rule change is 1.418e-14 for values and
1.966e-13 for scaled gradients. The largest scaled native XML finite-difference
error is 1.001e-8, below the unchanged 5e-7 gate. Native pointwise integrands
also agree within 1.388e-17 absolute. The lower 64→128 profile failed its
refinement gate at the standard Vertex cutoff; that failure and processor
are retained under `qualification-v1` and `refinement-repair-v1`. The scientific
kernel and numerical gates were unchanged. Twelve existing native vectors
were verified and reused; eighteen new vectors completed the campaign.

The direct default `vcr` approximation differs from the refined projection
by up to 0.17218% in these fixtures. Its default numerical policy is not
promoted. This remains a Coulomb-potential dependency, with no full Nieves
cross-section, RPA, threshold or tune closure.

The [isolated standalone receipt](../../audit/full-port-execution-2026-10-31/nuclear-coulomb/standalone-v1/receipt.json)
passes all three profiles (60 points and four input coordinates) in eager,
JIT, JVP and VJP modes, in 3.20 seconds. GENIE/XML/PDG paths were unavailable,
and loaded-image checks found no GENIE or ROOT runtime dependency. Four
analytic/domain tests also pass. The complete source, runtime, processor and
receipt identities are recorded in the [package seal](../../audit/full-port-execution-2026-10-31/nuclear-coulomb/seal.json).
