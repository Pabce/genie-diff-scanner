# Checked free MK single-pion production

The common compiler exposes `genie::MKSPPPXSec2020/NoPauliBlock` for one explicit free-hit SPP channel. Each manifest binds the native beam sign and flavor, current, hit, provider graph, native 18-resonance list, masses, widths and PDG Nπ branching array. It requires ordinary MK amplitudes, no Pauli blocking and no transverse enhancement. The constants and branching inputs are embedded and verified. Runtime prediction uses only the pure JAX port.

| Observable | Input row | Units per free nucleon |
| --- | --- | --- |
| `d4Sigma_dW_dQ2_dcostheta_pi_dphi_pi` | `[energy_GeV, W_GeV, Q2_GeV2, costheta_pi, phi_pi_rad]` | GeV⁻⁵ |
| `d3Sigma_dW_dQ2_dcostheta_pi` | `[energy_GeV, W_GeV, Q2_GeV2, costheta_pi]` | GeV⁻⁵ |
| `d2Sigma_dW_dQ2` | `[energy_GeV, W_GeV, Q2_GeV2]` | GeV⁻⁵ |
| `d2Sigma_dEprime_dcostheta` | `[energy_GeV, Eprime_GeV, costheta]` | GeV⁻³ |

```python
import json
from pathlib import Path

import jax
from genie_diff_scanner.core import Current, Interaction, Target, compile_model

jax.config.update("jax_enable_x64", True)
spec = json.loads(Path("config/compiled-mk-angular-ch2.json").read_text())
interaction = Interaction(
    14, Current.CC, Target(2112, 1, 0, "nucleon"), "SPP", 2112, "spp:2"
)
model = compile_model(spec, interaction=interaction, observable=spec["observable"])
result = model.evaluate(spec["parameters"], spec["anchors"])
jac = model.jacobian(spec["parameters"], spec["anchors"])
```

Pass all 29 distinct continuous XML controls. The adapter selects the 27 structural current coordinates by default. `WeinbergAngle` and `RES-NC-XSecScale` are inactive for CC. `CKM-Vud` and `RES-CC-XSecScale` are inactive for NC. The consumer registry gives the exact owner and dependent providers for shared elastic and axial inputs. One scalar feeds all uses of each shared XML value. Supply `free_parameters` for an ordered active subset, including an empty tuple. Jacobian columns, JVP seeds and VJP results use that same order. VJP contracts the checked forward Jacobian.

Qualification applies to exact retained manifests, nominal parameter vectors and regular rows. `raw_prediction` retains finite off-anchor values and their `UNQUALIFIED` status. `evaluate` exposes separate value and derivative statuses. Open kinematic zeros are marked `PHYSICAL_ZERO`. Malformed inputs, singular outgoing momentum, nonconverged rules, and derivative ties have separate markers. Hard XML and kinematic boundaries and exact background switches block ordinary derivatives. This is a pointwise XML derivative contract. Angular Jacobian zeros for moving W cuts provide no boundary-integral evidence.

W/Q² and outgoing densities retain live pion-angle integration with 32/64 Gauss refinement. The checked value and derivative differences use thresholds of 1e-7 and 1e-6, scaled by the fine-rule value with a 1e-25 floor. The outgoing density also retains the live change of variables and Jacobian. The four-dimensional angular density has eight checked channel groups. The two phi-integrated points use retained native mode-3 values and a four-azimuth AD identity. The two W/Q² points have retained native two-step XML finite differences. The outgoing muon pair uses the same native W/Q² finite differences transported through the fixed point Jacobian. The antitau outgoing point uses a retained native value and prior standalone AD. The phi and antitau points carry no direct native XML finite-difference claim.

Deterministic totals and finite bins remain in their separate standalone profiles. The common interface covers free-hit SPP densities only. [Low-level MK evidence](WEAK_RES_PORT.md) · [Qualification report](../../audit/continuous-campaign-2026-11-09/mk-dark-tranche/mk/REPORT.md)
