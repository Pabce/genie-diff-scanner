# Ordinary photon-resonance density

The literal PhotonRESPXSec profile qualifies 2,304 native values across
stationary p/n hits in C12/Ar40, six signed neutrino flavors, signed e/mu/tau/pion
final tags, E=1e5/1e6 GeV and both assume-free-nucleon flags. Broad nuclear values
use explicit species-count transport of pure per-hit responses; the actual C12
production-target derivative and isolated checks use 24 recorded states.
The native count is applied once, after its free-bit return.

All three owning XML controls (Xsec-Wmin, Q2Grid-Min, XGrid-Min), log-energy
and the two chart coordinates have 12 two-step native stencil checks on those
24 states. Maximum scaled derivative error is 6.608e-12; nominal value error
is 3.691e-15. Six focused tests and one isolated full raw JVP/VJP proof pass.
Wmin and XGrid-Min are locally inactive here; their moving-cut integral effects
require separate qualification. Raw gradient status remains unqualified.

The [seal](../../audit/full-port-execution-2026-10-31/photon-res/density-seal-v1/seal.json)
binds 798 identities, 61 native vectors, 39,456 rows and 102 runtime images.
[Independent review](../../audit/full-port-execution-2026-10-31/review-photon-res/qualified-results-v1/result.json)
reconstructs the saved native comparisons, all stencils and both raw operators.
No native or JAX science was repeated by the review.

All twelve external SF tables are pinned to exact SHA256/Git-blob identities
at upstream commit 25ea060c7e42c8492c95be69360699fb81d4fcae. Their native spline
values match 36,000 knot/interior/range probes to 7.189e-16. The implementation
retains native not-a-knot interpolation, negative cubic values and the asymmetric
zero-neighbor branch. The strict loader does not repair or regenerate tables;
PDF/QED table production remains phase two. External table bytes remain local
runtime assets and are not redistributed in this repository.

Pre-pilot source review fixed two input guards: malformed table rows now fail
before loading, and bare nucleon targets are excluded from this nuclear profile.
Original source/tests/build receipts are preserved in the guard bridge.
The selected native resonance/interference formula and normalization were unchanged.

Values use GeV⁻² per nucleus per dn1 dn2. The literal native Integral,
other SF assets, pole or mass-branch regions, broad topology derivatives,
full totals and complete high-energy tunes remain unqualified.
Physical cut/table discontinuity coincidences do not inherit derivative
qualification from numerical partition merging.

The [regular finite-bin seal](../../audit/full-port-execution-2026-10-31/photon-res/integral-seal-v1/seal.json)
now qualifies two C12 E=1e5 GeV bins, n1=[-.5,.4], n2=[.3,.45].
The pion profile has active Wmin=8 GeV; the charged profile has active
Xmin=3e-4. All three owning XML controls, log-energy and four bin edges
have 32 two-step native derivative checks, maximum discrepancy 1.162e-9.
Pure 8/4 to 16/8 value and full-gradient refinement, four independent
adaptive comparisons, two isolated full-eight-coordinate operator proofs
and six tests pass. The seal binds 132 native integrals and 1,021 identities.
[Independent review](../../audit/full-port-execution-2026-10-31/review-photon-res-integrals/results-v1/result.json)
reconstructs all saved evidence without rerunning science. The original
test-fixture and reviewer-bookkeeping failures are preserved.

Live XML cuts, table knots and resonance partitions carry their ordinary
derivatives. A nonempty bin reaching the native pole or outgoing-mass branch
is explicitly unsupported; an empty cut intersection is a physical zero.
This qualification uses fixed masses and the twelve pinned SF assets. It
does not extend to cut/table-jump coincidences, general full totals or tunes.
