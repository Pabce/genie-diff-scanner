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

The [seal](../audit/full-port-execution-2026-10-31/photon-res/density-seal-v1/seal.json)
binds 798 identities, 61 native vectors, 39,456 rows and 102 runtime images.
[Independent review](../audit/full-port-execution-2026-10-31/review-photon-res/qualified-results-v1/result.json)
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
A separate regular finite-bin implementation and active-cut pilots are in progress;
its physical cut/table discontinuity coincidences do not inherit derivative
qualification from numerical partition merging.
