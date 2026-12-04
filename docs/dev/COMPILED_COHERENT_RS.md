# Compiled original Rein–Sehgal coherent pion

The common `compile_model` API exposes
`genie::ReinSehgalCOHPiPXSec/Default` in the stationary nuclear rest frame.
Both manifests declare the same hash-locked pion table and explicit constants
and masses. They differ in the discrete modified-PCAC selector. Use the
repository-relative asset path from the checkout root or set it explicitly.
[PCAC on](../../config/coherent-rs-pcac-on.json) ·
[PCAC off](../../config/coherent-rs-pcac-off.json)

| Observable | Input columns | Measure | Profile |
| --- | --- | --- | --- |
| `d2Sigma_dxdy` | energy_GeV, x, y | GeV⁻² per nucleus per unit x and y | C12 and Ar40, all six signed neutrinos, CC and NC, either PCAC setting |
| `support_split_total` | energy_GeV | GeV⁻² per nucleus | C12 νμ CC and C12 ντ CC with modified PCAC, Ar40 anti-νμ NC with either setting |

The NC calculation is independent of the PCAC selector. Supply a
`COH` interaction without a struck species or native-channel selector.

```python
import jax
jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Target, load_model_manifest

manifest = load_model_manifest("config/coherent-rs-pcac-on.json")
interaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), "COH")
model = compile_model(manifest, interaction=interaction, observable="support_split_total")
prediction = model.evaluate(manifest["parameters"], [[1.0]])
jacobian = model.jacobian(manifest["parameters"], [[1.0]])
```

The three continuous XML coordinates are `COH-Ma`, `COH-Ro` and
`COH-ReImAmpl`. At fixed chart coordinates each affects the integrand,
and the pion-table knots, threshold and PCAC boundary are independent of
these three coordinates. `COHXSec` reads `COH-Q2-min`, `COH-Q2-max` and
`COH-t-max`. The original RS xy branch leaves those reads inactive. The
total exposes them as metadata in `parameter_registry` and
`integrator_reads`, outside `parameter_names` and the derivative selection.

`raw_prediction` preserves the low-level value and gradient statuses and
its unknown error. `evaluate` additionally checks the total value refinement
and vetoes derivatives at density PCAC or table-knot coincidences within
roundoff. These vetoes preserve the primal and include both sides of a
knot. The raw geometry statuses also retain the neutral-current opening
and total endpoint coincidences. Jacobian, JVP and VJP check the resulting
gradient status and use the caller's ordered XML selection. Checked
composition preserves the child status and selection.

The default total uses the original eight-panel log-x rule with
`(y_order, x_order) = (12, 16)` and `(20, 24)`. The reported error is
the absolute difference. Value refinement divides that difference by
`max(abs(F), 1e-28)` and compares it to `2e-7`. The Jacobian comparison
also multiplies each entry by `max(abs(p), .1)` and uses a `2e-6` gate.
JVP and VJP comparisons use the corresponding absolute-weighted budgets
for the requested direction or cotangent. These are numerical diagnostics.
`CoherentRSNumerics` permits an explicit alternate y pair with x order
four above each y order.

The saved native comparison domain consists of 192 density points, three
selected density points with two-step XML finite differences, and three
deterministic totals with the same XML checks. The totals are C12 νμ CC
at 1 GeV, Ar40 anti-νμ NC at 5 GeV and C12 ντ CC at 5 GeV. Other
energies in these profiles have runtime numerical checks. The native
stochastic `COHXSec::Integral`, moving nuclear targets, arbitrary
pion-table deformations and complete tune composition have separate
qualification requirements. [Native evidence](COHERENT_RS_PORT.md) ·
[Adapter acceptance](../../audit/continuous-campaign-2026-11-09/integral-adapter-tranche/coherent-rs/REPORT.md)

## Heading 14 manifests

The `heading14-rs-v1` manifests use the sealed ion-mass catalogue and expose
`xy_bin` with columns `(E, x_lower, x_upper, y_lower, y_upper)`. The rule
intersects the box with live native support, including the modified PCAC
boundary. The total and density keep their existing names and support signed
CC/NC ions. Legacy manifests retain their recorded bounds.
[PCAC on](../../config/coherent-rs-heading14-pcac-on.json) ·
[PCAC off](../../config/coherent-rs-heading14-pcac-off.json)

On the heading-14 manifests, the checked operators hold kinematics fixed and
differentiate `COH-Ma`, `COH-Ro` and `COH-ReImAmpl`. Pion-table knots, PCAC
support and phase-space endpoints stay fixed in these directions. A finite value at
one of those fixed boundaries retains its ordinary XML derivatives. Raw
predictions retain the kinematic boundary diagnostic and legacy manifests
retain the original conservative operator policy.

Heading-14 manifests accept the literal native WeakMix branch with
`Current.MIXED` and `native_channel="Weak[CC+NC+interference]"`.
It uses the NC amplitude, neutral pion and native neutral final-lepton
branch. Other mixed-current markers are outside this direct interface.
