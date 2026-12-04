# Compiled ordinary dark DIS

The common compiler supports the explicit stationary
`genie::QPMDMDISPXSec/Velocity0` and `Velocity2` overlays on C12,
with a selected proton or neutron hit. Use an `Interaction` with current
`EXOTIC`, process `DarkMatterDIS`, and a signed dark probe. The
ordinary BY/BYPDF providers use the pinned local GRV98 LO grid and
ROOT triangle topology. The manifests declare their SHA-256
identities. The optional free-nucleon bit returns per nucleon for
the ordinary density; otherwise the density includes the native
species factor once.
[Velocity0 manifest](../../config/compiled-dark-dis-velocity0.json) ·
[Velocity2 manifest](../../config/compiled-dark-dis-velocity2.json)

| Observable | Point columns | Measure |
| --- | --- | --- |
| `dSigma_dxdy` | E in GeV, x, y | GeV⁻² per dx dy, with the declared normalization |
| `W_Q2_bin` | E in GeV, W lower/upper in GeV, Q² lower/upper in GeV² | GeV⁻² per C12 nucleus, selected hit |

The finite bins are the positive-dark Velocity0 proton and Velocity2
neutron contributions. They integrate the ordinary density using
`dx dQ²/(2 M E x)` and retain the existing live support and panel maps.
The retained derivative chart is E=20 GeV, W from 1.4 to 1.8 GeV and
Q² from 0.5 to 1.2 GeV² with the 12×12 to 20×20 rule and exact
sealed nominal XML vector. Checked values can be returned for other
regular coordinates or parameter vectors, with unqualified active
derivatives. Changing the manifest defaults does not change the
qualified vector.

The 28 independent overlay XML coordinates are namespaced by
`cross_section:`, `structure:` and `pdf:`. The parent weak/EM scales
and Weinberg angle, unused velocity charges, structure CKM/Weinberg
and charm reads, and masked structure `PDF-Q2min` remain represented
as inactive. The latter classification requires the structure floor
to stay strictly below the independent BYPDF floor. Changing that
ordering gives an unsupported checked prediction while the raw
prediction remains available. The native ordinary structure-function
process veto makes the negative dark probe a physical zero in this
profile. It has an empty XML selection. The Aivazis charm child is
process-vetoed and its fixed reads are outside the overlay coordinates.

The full active selection on either nominal bin includes
`structure:LowQ2CutoffF1F2`. That coordinate equals 0.8 GeV² at the
retained XML vectors, where its moving finite-rule cut coincides
with fixed numerical cuts. The checked gradient is undefined
for that selection. The maximal regular selection omits this
one direction and retains 15 or 14 active coordinates. The original
raw 28-column coalesced-rule outputs and native centered stencils
remain useful numerical diagnostics. The separate Cut21 continuum
proof covers its own owning-density profile.

```python
import jax
jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Target, load_model_manifest

spec = load_model_manifest("config/compiled-dark-dis-velocity0.json")
state = Interaction(2000010000, Current.EXOTIC, Target(1000060120, 12, 6),
                    "DarkMatterDIS", 2212)
full = compile_model(spec, interaction=state, observable="W_Q2_bin")
selected = [key for key in full.free_parameters
            if key != "structure:LowQ2CutoffF1F2"]
model = compile_model(spec, interaction=state, observable="W_Q2_bin",
                      free_parameters=selected)
jacobian = model.jacobian(spec["parameters"], [[20., 1.4, 1.8, .5, 1.2]])
```

`raw_prediction` preserves raw statuses and unknown errors. The checked
value and XML derivative refinement gates are 2e-7 and 3e-6; the
derivative comparison uses `max(abs(parameter), .1)` and the
fine value magnitude with a finite floor. JVP and VJP contract the
selected forward Jacobian and use the associated weighted budgets.
Checked composition retains child failures. Ordinary-density off-vector
inputs that pass numerical guards do not extend native FD qualification
beyond the recorded vectors and stencils. The owning total, native
default26 alias map, DMBY, hit-quark-selected process bypass,
nuclear motion and complete tunes remain separate qualification work.
[Density evidence](DARK_DIS_PORT.md) ·
[Finite-bin evidence](DARK_DIS_INTEGRALS_PORT.md) ·
[Cut21 continuum proof](../../audit/continuous-campaign-2026-11-09/parallel-tranche/dark-cut21/REPORT.md)
[Compiled acceptance](../../audit/continuous-campaign-2026-11-09/mk-dark-tranche/dark-dis/REPORT.md)
