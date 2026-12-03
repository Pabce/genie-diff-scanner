# Checked Alvarez–Ruso coherent pion

`compile_model` accepts `genie::AlvarezRusoCOHPiPXSec` with its native `Default`
and `Fast` configurations. Both manifests define the ordinary deterministic
current-state measure. The difference between the native owning integrations
is numerical policy. The compiled calculation uses pure JAX x64 and the
sealed ion-mass asset. It does not load a GENIE library or external wave cache.
[Default manifest](../../config/coherent-ar-heading14-v1.json) ·
[Fast manifest](../../config/coherent-ar-heading14-fast-v1.json)

| Observable | Input after incident energy | Units per nucleus |
| --- | --- | --- |
| `d5Sigma_dEprime_dOmegaL_dOmegaPi` | lepton energy, lepton polar angle, pion polar angle, relative azimuth | GeV⁻³ per unit lepton and pion solid angles |
| `d2Sigma_dEprime_dcostheta` | lepton energy, lepton cosine | GeV⁻³ per unit cosine |
| `lepton_energy_angle_bin` | lepton-energy lower and upper, cosine lower and upper | GeV⁻² |
| `full_support_total` | no additional coordinate | GeV⁻² |

Use a typed `COH` interaction with a signed neutrino, a stationary ion of A>1,
CC or NC, and no hit-nucleon selector. The outgoing projection integrates the
pion angles and common lepton azimuth once. Finite bins intersect the native
kinematic support. Their values are integrals, not bin averages.

The compiled code rebuilds the wavefield at each live outgoing lepton energy
and uses it across the transfer nodes at that energy. No state crosses
prediction calls. It preserves the native A-dependent harmonic/Fermi geometry,
optical inputs, massive lepton and pion support, and the direct/crossed Δ
branches. The native wrapper's pointer cache and tolerant energy reuse remain
separate literal behaviors.

There are no active continuous owning physics XML coordinates in either
configuration. Jacobian, JVP and VJP accept empty XML selections, check the
requested prediction, and produce empty or zero operators. Their statuses
confer no claim about kinematic derivatives.

Point values preserve low-level domain status. The outgoing and finite-bin
observables use two deterministic rules and report their difference. The
full-support total uses embedded energy-panel refinement and checks the
independent transfer/polar rule pair. `CoherentARNumerics` exposes the rule
orders, tolerances and energy-panel budget. Exhausting that budget retains
the raw estimate and reports `NONCONVERGED`. The error is a numerical
refinement diagnostic, not an uncertainty estimate. The earlier accepted C12
profile and the broader heading's native comparison evidence retain separate
scope.

[Source domains and native owner behavior](../../audit/heading-closure-2-14-18-2026-11-10/heading14-coherent-diffractive/SOURCE_DOMAIN.md) ·
[Prior accepted C12 total](COHERENT_AR_FULL_TOTAL_ACCEPTANCE.md)

The explicit literal native `Current.MIXED` profile uses
`native_channel="Weak[CC+NC+interference]"`. A fresh native current switch
returns a structural zero for that marker. The checked four observables
validate their coordinate inputs and return the corresponding empty XML
operators.

The adaptive policy also exposes `seed_energy_panels` and
`energy_error_fraction`. The defaults are 2 and 0.25. The panel budget must
cover every seeded chart interval, including collapsed intervals. Each
embedded rule may use at most half the configured error budget. The final
check always includes both energy diagnostics and the absolute difference
between the two independently refined values.
