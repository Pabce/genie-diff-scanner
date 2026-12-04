# Compiled stationary single kaon

The common compiler exposes the named
`genie::AlamSimoAtharVacasSKPXSec2014/Default` profile for stationary C12
positive muon neutrino CC. The manifest pins the literal matrix's constants,
the lepton mass, and the six owning XML defaults. The named
`AlamSimoAtharVacasSKXSec` dependency is explicit. The adapter uses the
repository's independent deterministic quadrature of the ordinary density.
[Manifest](../../config/strange-kaon-c12.json)

| Observable | Point columns | Measure |
| --- | --- | --- |
| `d4Sigma_dTl_dTk_dcostheta_dphi` | E, Tl, Tk, cosθ, φₖq | GeV⁻⁴ per nucleus |
| `d2Sigma_dTl_dcostheta` | E, Tl, cosθ | GeV⁻³ per nucleus |
| `reaction_total` | E | GeV⁻² per nucleus for one reaction |
| `reaction_sum_total` | E | GeV⁻² per nucleus, one row per reaction |

E, Tl and Tk are in GeV, and φₖq is in radians. Use process `SingleKaon`.
Select `NN` or `NP` with neutron hit PDG 2112, or `PP` with proton hit
PDG 2212. The summed observable requires neither selector and constructs
the three source-required channels in NN, NP, PP order. All three rows
share the same six XML values. The density already applies the native
species factor. The native assume-free selector has no effect on this
factor or any supported observable. Each outgoing row integrates dTk dφₖq
with live recoil support.

```python
import jax
jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Target, load_model_manifest

spec = load_model_manifest("config/strange-kaon-c12.json")
carbon = Target(1000060120, 12, 6)
interaction = Interaction(14, Current.CC, carbon, "SingleKaon", 2112, "NN")
model = compile_model(spec, interaction=interaction, observable="reaction_total")
prediction = model.evaluate(spec["parameters"], [[2.0]])
jacobian = model.jacobian(spec["parameters"], [[2.0]])
```

The six selectable coordinates are `CKM-Vus`, `PionDecayConstant`, `SU3-D`,
`SU3-F`, `AnomMagnMoment-P` and `AnomMagnMoment-N`. Jacobian, JVP and VJP
respect the requested coordinate order. VJP contracts the cotangent with
the selected forward Jacobian, avoiding reverse compilation of the large
literal matrix scan. The raw prediction retains the
original value, gradient status and unknown error, including negative
unqualified densities and singular or excluded points. Checked evaluation
retains explicit failures and boundary derivative vetoes, and performs
separate value refinement for integrated observables. The component-first
sum preserves each child's statuses and errors. A required failed row
makes the total unavailable.

The outgoing default uses 64/32 to 128/48 Tk/azimuth orders. Reaction totals
use 16/16/32 to 32/32/64 momentum/angle/Tk, and the independent accepted NN
kernel is retained. Total XML derivative eligibility requires E=2 GeV and
that exact coarse/fine rule pair. Other energies and alternate rules can
return numerically checked values. The relative value diagnostic is
`2e-7`. The XML diagnostic uses `3e-6` after multiplying by
`max(abs(p), .1)` and dividing by `max(abs(F), 1e-28)`. Directional operators
use the corresponding absolute-weighted budgets. Numerical derivative
availability is distinct from the saved native qualification domain.

The sealed evidence covers recorded density and outgoing points and the
three E=2 GeV reaction integrals and source-complete sum. The full-order
NP/PP Jacobian, JVP and VJP are computationally substantial. Their
scientific evidence comes from the unchanged kernels and the accepted
operator receipts. The owning stochastic integral, nuclear folding,
broader targets or probes, and full-tune composition remain outside this
certificate.
[Density evidence](STRANGE_KAON_PORT.md) ·
[Reaction evidence](STRANGE_KAON_REACTION_INTEGRALS.md)
[Compiled acceptance](../../audit/continuous-campaign-2026-11-09/remaining-family-tranche/kaon/REPORT.md)
