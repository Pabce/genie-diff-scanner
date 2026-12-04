# Compiled Patton CEvNS interface

`core.cevns.compile_cevns`, also available through `core.compile_model`, exposes
the existing [Patton kernel](CEVNS_PORT.md) and its
[separate moment/transfer checks](CEVNS_INTEGRALS_PORT.md). It runs in JAX x64
without GENIE or ROOT. The reference manifests are `config/cevns-patton-*.json`.
They name the native algorithm and integrator dependency, explicit constants,
target mass and XML defaults. No response asset is required.

The supported interaction is NC `CEvNS`, with no hit nucleon or channel selector,
one of the six signed neutrino probes, and He4, C12, Ar40 or Pb208. These are
explicit density profiles, not unrestricted nuclear or tune coverage.

| Observable | Input row | Units per nucleus |
| --- | --- | --- |
| `dSigma_dQ2` | E, Q² | GeV⁻⁴ |
| `native_dSigma_dTA` | E, Q² | GeV⁻³ |
| `support_split_total` | E | GeV⁻² |
| `Q2_bin` | E, Q² lower, Q² upper | GeV⁻² |
| `recoil_bin` | E, TA lower, TA upper | GeV⁻² |

E and TA are in GeV; Q² is in GeV². The native recoil density deliberately takes
Q² as its evaluation coordinate and returns density with respect to TA. Its
Jacobian is retained exactly. Point evaluations keep native positive support
above the total's 4E² endpoint; finite integrals intersect the native support.

`nuclear-density-moment-gsl-upper-limit` is the one active XML coordinate.
The manifest separately records `WeinbergAngle`, which is inactive because
native Fp is zero. It appears in the disposition registry and cannot be selected
for fitting. Other native reads retain their numerical/discrete dispositions.
The manifest constants are explicit phase-two inputs fixed to this reference
profile, not silently presented as XML derivatives.

`CEvNSNumerics` defaults to moment rules 512→1024 and transfer rules 64→128.
Every value must pass the independent four-moment gate at 1e-8 and the summed
density/transfer error gate at 1e-7. Every active derivative must separately
pass the sum of its two refinement errors at 1e-6, scaled by
max(|derivative|, |value|/max(1, |upper multiplier|)). These are empirical
quadrature estimates, not rigorous bounds or model errors. Coarse unresolved
moments reject even a clamped-zero cross section.

`evaluate` reports acceptance for the one active XML coordinate after that
derivative check. `raw_prediction` retains unknown raw numerical errors.
`jacobian`, `jvp` and `vjp` use the checked derivative; an empty selection has
zero columns. Undefined support boundaries, malformed inputs and unresolved
quadrature remain distinct and reject derivative operations. The live
form-factor root, integration bounds, moment ratios and recoil transformation
are all differentiated. No higher-order derivative qualification is implied.

Native validation uses the previously converged moment profile and independent
integrals of native XSec. The loose native default moments and owning
`CEvNSXSec::Integral` remain unqualified. The adapter does not establish tune
dispatch or expand the native evidence to every numerically accepted input.

[Tranche acceptance](../../audit/continuous-campaign-2026-11-09/remaining-family-tranche/cevns/acceptance.json)
records the source/runtime hashes, standalone guarded checks and native
comparison matrix. No native calculation was repeated.

## Full target and numerical profile interface

Use `make_cevns_manifest` for any checked native catalogue isotope. The
original four manifests continue to select the historical numerical profile.
Extended manifests keep the native-default and converged profiles explicit.

```python
import jax
from genie_diff_scanner.core import Current, Interaction, Target, compile_model
from genie_diff_scanner.core.cevns_extended import make_cevns_manifest
from genie_diff_scanner.core.cevns_dispatch import compile_cevns_dispatch

jax.config.update("jax_enable_x64", True)
target = Target(1000010020, 2, 1)
interaction = Interaction(-16, Current.NC, target, "CEvNS")
spec = make_cevns_manifest(target.pdg, upper_multiplier=.2)
model = compile_model(spec, interaction=interaction, observable="support_split_total")
p = spec["parameters"]
prediction = model.evaluate(p, [[.03], [.2]])
jac = model.jacobian(p, [[.03], [.2]])

owner = compile_cevns_dispatch(
    tune="GVLE18_01a_00_000", generator_list="CEvNS",
    interaction=interaction, observable="native_default_owning_integral",
)
native_numerical = owner.evaluate({"nuclear-density-moment-gsl-upper-limit": 10.}, [[.03]])
```

The extended interface adds the recoil-coordinate point `dSigma_dTA` with
input `[E, TA]`, plus `flux_average_total`, `flux_average_Q2_bin`, and
`flux_average_recoil_bin` in the converged profile. The flux manifest
supplies `energy_knots_GeV`, `heights`, `units` and `normalize`. The
total uses a zero-column input row `[[]]`. The two flux-bin observables
take only the two bin endpoints. Normalized flux results are GeV⁻² per
nucleus. An unnormalized flux result carries the declared flux-height units
times GeV in addition to the cross-section units. Flux heights are separate
experimental inputs fixed in that compiled recipe.

The `native_default` profile exposes both differential measures and the
actual owning numerical integral. Its raw numerical value may be zero
because the native rule missed support. In that case the checked value is
nonconverged and has no accepted total. `CEvNSExtendedNumerics` exposes
independent moment, transfer, flux and adaptive workspace controls.
[Full support, numerical profiles and dispatch](CEVNS_HEADING15.md)
