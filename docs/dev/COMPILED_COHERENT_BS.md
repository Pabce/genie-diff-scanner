# Compiled non-FM Berger–Sehgal coherent pion

The common `compile_model` API exposes the stationary non-FM
`genie::BergerSehgalCOHPiPXSec2015/Default` density and deterministic
support-split total. The two manifests select the carbon interpolation and
high-energy RS-style response, or the RS-style response throughout. Both use
the Berger pion–nucleon fit. Each manifest declares the pinned portable fit
and carbon-table asset, target and lepton masses, and the explicit physical
constants. The adapter verifies the asset bytes at construction. Run the
repository-relative manifests from the checkout root or supply the matching
asset through an explicit path. [Carbon manifest](../../config/coherent-bs-carbon.json) · [RS-style manifest](../../config/coherent-bs-rs.json)

| Observable | Input columns | Measure | Available profile |
| --- | --- | --- | --- |
| `d2Sigma_dQ2dy` | energy_GeV, Q2_GeV2, y | GeV⁻⁴ per nucleus | C12 and Ar40, all six signed neutrinos, CC and NC |
| `support_split_total` | energy_GeV | GeV⁻² per nucleus | C12 positive muon neutrino, CC and NC |

Use an `Interaction` with process `COH`, a nuclear target and no selected
hit species. The example evaluates the carbon-response C12 CC density at
E=3 GeV, Q²=0.1 GeV² and y=0.4.

```python
import jax
jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Target, load_model_manifest

spec = load_model_manifest("config/coherent-bs-carbon.json")
interaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), "COH")
model = compile_model(spec, interaction=interaction, observable="d2Sigma_dQ2dy")
parameters = {key: spec["parameters"][key] for key in model.parameter_names}
prediction = model.evaluate(parameters, [[3.0, 0.1, 0.4]])
jacobian = model.jacobian(parameters, [[3.0, 0.1, 0.4]])
```

The point consumes `COH-Ma`, `COH-Ro` and `CabibboAngle`. The total adds
the separate `integrator::COH-Q2-max` coordinate. The non-FM branch integrates
from epsilon, and the integrator reads `COH-Q2-min` and `COH-t-max` without
using them in this branch. Neither is an operator coordinate. The Cabibbo
read is configured but inactive for NC. It stays in the complete parameter
dictionary and cannot be selected for derivatives there. The carbon branch
has a locally inactive `COH-Ro` at points where Tπ is at or below 1 GeV.
It stays selectable because it is active on other points and in the total.

The point model retains the native 100 logarithmic t midpoint cells. The
total uses the accepted 12→20 outer rule with 8 y and 6 Q² resolution panels.
It differentiates the moving cap and all resulting panel boundaries. When
the cap is selected, a source-aligned chart guard rejects cap-dependent
intersections that collide with distinct fixed or moving outer cuts. It also
rejects interior carbon response cuts colliding with inner numerical
resolution cuts at outer quadrature nodes. Identical Tπ=0 and Tπ=1 curve
copies share their cap motion. The total's default value gate is
`1e-30 + 2e-6 |F|`. Jacobian refinement compares each entry against
`(1e-30 + 2e-5 |F|)/max(|p|, .1)`. JVP and VJP diagnostics use the
absolute weighted sums of these budgets. A single direction does not certify
each Jacobian column. Use `CoherentBSNumerics` to select another explicit
coarse/fine pair and tolerances. The 12→20 certificate belongs to the
recorded default pair and native profile.

`raw_prediction` preserves the original status and unknown quadrature
errors. `evaluate` checks total value refinement and exposes eligibility
for numerical derivatives. The derivative operators check their own
refinement and reject failures. Missing or wrong pion assets fail at
construction. The model requests checked composition so required child
statuses are preserved. For an NC component with distinct parameter
bindings, select the active global keys explicitly when forming a
derivative operator. [Checked sums](CHECKED_COMPONENT_SUMS.md)

The bounded native evidence is C12 and Ar40 density at the recorded signed
probe points, plus four C12 positive-muon-neutrino E=3 GeV total profiles
across currents and response settings. The total integrates the ordinary
non-FM density. The native stochastic `COHXSec::Integral`, the finite-mass
model, arbitrary geometry or table derivatives, and complete tune
composition retain their separate qualification requirements.
[Density evidence](COHERENT_BS_PORT.md) · [Total evidence](COHERENT_BS_INTEGRALS.md)

## Heading 14 manifests

The `heading14-bs-v1` manifests use the sealed ion-mass catalogue for all
signed weak coherent channels. `q2y_bin` takes `(E, Q2_lower, Q2_upper,
y_lower, y_upper)`. `full_support_total` and `q2y_bin` integrate the native
density without the numerical owner Q² rectangle. `support_split_total`
keeps that rectangle and its separate active upper cap. Both constructions
retain the original non-FM 100-cell t measure. Legacy manifests retain the
recorded profiles.
[Carbon response](../../config/coherent-bs-heading14-carbon.json) ·
[RS-style response](../../config/coherent-bs-heading14-rs.json)

For a cap above the owner's lower Q² edge, its XML derivative integrates the
native density on the upper face over the supported y intervals. The affine
x, COM and response boundaries and the charged-current PCAC boundary
intersect a fixed cap at isolated y values. The face integral therefore has
the same limit from both cap directions, including when a quadrature split
coincides with that cap. Each operator checks the face at both numerical
orders. The legacy manifests retain their original cap-domain checks.

Heading-14 manifests accept the literal native WeakMix branch with
`Current.MIXED` and `native_channel="Weak[CC+NC+interference]"`.
It uses the NC amplitude, neutral pion and native neutral final-lepton
branch. Other mixed-current markers are outside this direct interface.
