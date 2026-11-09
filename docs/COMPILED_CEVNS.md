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

[Tranche acceptance](../audit/continuous-campaign-2026-11-09/remaining-family-tranche/cevns/acceptance.json)
records the source/runtime hashes, standalone guarded checks and native
comparison matrix. No native calculation was repeated.
