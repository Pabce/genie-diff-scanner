# Common standalone model and component interfaces

`genie_diff_scanner.core.compile_model` now adapts four explicit family profiles to
values, selected Jacobians and matrix-free JVP/VJP. It consumes an immutable
manifest, typed `Interaction`, requested observable, `Numerics` and optional
active-parameter selection. Unsupported models, selectors, targets, processes,
observables or coordinates fail explicitly. It requires JAX x64. The existing
free Rosenbluth adapter and C12 APIs remain available unchanged.

```sh
.venv/bin/python examples/components/inclusive_models.py
```

Supported initial adapters:

| Native family | Observables | Active XML coordinates |
| --- | --- | --- |
| StrumiaVissaniIBDPXSec | Raw native or supported dσ/dQ², total, Q² bin, total-lepton-energy bin | Six named IBD controls |
| NuElectronPXSec | dσ/dy, native or full-support total, recoil-energy/angle rectangle | WeinbergAngle |
| H3AMNuGammaPXSec | Total-only requested hit-species contribution | AMNuGamma-Gw |
| LwlynSmithQELCCPXSec/Dipole | COM angular density, transformed Q² density, support-split total | All 42 BBA07/Dipole CC coordinates |

Measures carry natural GeV units and explicit per-nucleon, per-nucleus or
per-electron normalization. H3's input coordinate names struck-nucleon-rest
energy; it does not apply a nuclear boost. SV supports stationary free p/n only,
with its physical and raw-native support contracts kept distinct. NuElectron
keeps native total-provider cuts separate from the full raw-support integral.
For an explicit electron target, the native total provider loses the free-target
bit and uses Z=0. The common adapter rejects that diagnostic `native_total`
request; `full_support_total` provides the physical free-electron integral.
No two-dimensional delta measure or total-only placeholder is relabeled as an
ordinary differential density. See the family documents for exact domains.

`evaluate(parameters, points)` returns one component, numeric value/gradient
statuses and refinement diagnostics. A finite numerical result does not extend
the model's receipt-backed qualification domain. Scalar XML leaves are always
converted to float64, including integer spellings. Parameters must exactly match
the resolved active dependencies; inherited inactive constants cannot be selected
as apparently supported fit controls. Constant or empty fit selections are
permitted, with a correctly shaped zero-coordinate Jacobian.

IBD and free-CCQE integrals compare the requested order with twice that order.
Results exceeding the explicit absolute/relative tolerances carry
`NONCONVERGED`; `Prediction.total` then returns NaN. Jacobian/JVP/VJP calls check
their corresponding derivative at both orders and reject failed refinement.
These differences are convergence diagnostics, not rigorous error bounds or
physics uncertainties. Algebraic integrals have zero quadrature error. Every
derivative request rejects invalid predictions and nonfinite derivative results.

The [free CCQE adapter](COMPILED_FREE_CCQE.md) preserves the full COM measure.
Its named `support_split_total` has a separate reference numerical profile from
the unsplit native owning integral, and exact support ties reject derivatives.

`compile_sum` takes named components and an exact required-component list.
Missing, duplicate or coordinate/measure/target/probe-incompatible components
fail before evaluation. Default parameter identities are `(component, XML key)`;
sharing requires an explicit per-consumer binding. Equal XML spellings do not
establish shared physics. Evaluation retains every component, and a total
requires each to be finite and valid. Numerical and derivative refinement checks
operate before component summation, so cancellation cannot conceal failures.

The sum is an explicit recipe, **not automatic native tune closure**. The caller
must supply physically nonoverlapping channels; alternative models are not
automatically recognized as overlapping. `native_tune_qualified` remains false.
[Fixed-break flux averaging and target-number mixtures](FLUX_MIXTURE_OBSERVABLES.md) now compose explicit CompiledModel totals/bins with their own bounded certificate. Moving energy thresholds, broader native hybrid routing, remaining family adapters and complete tune manifests remain P19 work.

The tests compare compiled SV points/totals and NuElectron points/totals against
the independent native fixtures, compare the H3 species sum against native
species values, exercise operator duality and selected finite differences, and
recover one identifiable positive H3 coupling in a bounded synthetic fit. The
positive fit bound removes the fourth-power sign degeneracy; no experimental
fit or full-tune qualification is implied.

The [general named SuSAv2 QE compiled adapter](COMPILED_SUSAV2_QE.md) is independently accepted for the saved C12/Ar40 point/bin profiles. Ten isolated operator profiles, three direct-value checks and38sealed native derivative comparisons pass with no native resampling. Numerical availability remains separate from native qualification; Default, general geometry and owning totals remain unqualified.

[Explicit component-sum flux observables](COMPONENT_FLUX_MIXTURES.md) now preserve every required channel before weights and sums. The bounded GVLE Default anti-nue H1 native-total flux profile passes all7XML and4experimental derivatives,29native configurations and5guarded operator modes; normalized single-target abundance cancels exactly. Moving energy thresholds and complete tune qualification remain open.

The [baseline SuSAv2 MEC compiled adapter](COMPILED_MEC.md) is independently accepted for five saved point/bin profiles, with 20 tests and 54 two-step native derivative comparisons. No native science was repeated. Weak profiles require the explicit diagnostic tensor; the original weak asset, optional W maps, owning totals and full tunes remain unqualified.

The opt-in [checked component sum](CHECKED_COMPONENT_SUMS.md) preserves actual child value and gradient statuses, including failures that a finite raw kernel could conceal. Twenty-five tests and the saved 59-energy GVLE H1 recipe pass; public values and operators remain bitwise identical on the valid recipe. This adds no physics or tune qualification. Legacy composition remains unchanged.

Free-CCQE components declare a mandatory checked-composition contract. Public
`compile_sum` routes recipes containing them through `compile_checked_sum`, so
exact-boundary failures survive composition. Unmarked legacy recipes retain
their existing behavior.
