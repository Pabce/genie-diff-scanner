# Checked free Ahrens dark-matter elastic density

The common compiler exposes `genie::AhrensDMELPXSec` in `Velocity0` and `Velocity2` for the stationary free-hit observable `dSigma_dQ2`. An input row is `[energy_GeV, Q2_GeV2]`. The result is in GeV⁻⁴ per free nucleon. The native reference rows set the assume-free bit and return before nuclear suppression and species multiplicity. The runtime has no native calls.

```python
import jax
from genie_diff_scanner.core import Current, Interaction, Target, compile_model, load_model_manifest

jax.config.update("jax_enable_x64", True)
spec = load_model_manifest("config/compiled-dark-elastic-velocity0-chiral-p-dm.json")
interaction = Interaction(
    2000010000, Current.EXOTIC, Target(2212, 1, 1, "nucleon"),
    "DarkMatterElastic", 2212,
)
model = compile_model(spec, interaction=interaction, observable="dSigma_dQ2")
prediction = model.evaluate(spec["parameters"], spec["anchors"])
jac = model.jacobian(spec["parameters"], spec["derivative_anchors"])
```

The 16 manifests bind the two velocity modes, nominal and chiral XML values, proton and neutron hits, and particle and antiparticle beams. They pin the owning integrator identity, free bit, 0.1 GeV dark mass, 0.3 GeV mediator mass, hit mass and native Q² floor. Pass the complete map of 20 owning XML controls. The default derivative selection follows the model XML order and keeps 17 controls for Velocity0 or 15 for Velocity2. An ordered `free_parameters` subset, including an empty tuple, defines the Jacobian columns, JVP seeds and VJP output order.

| Inactive controls | Reason |
| --- | --- |
| `DMEL-Mp` in both modes | Loaded but unused in the density expression |
| `DMEL-Mpi` in both modes | The pion-pole terms cancel in the sum of up and down pseudoscalar factors |
| `DarkScalarCharge` in Velocity0 | The fermion amplitude uses the left and right dark charges |
| `DarkLeftCharge`, `DarkRightCharge` in Velocity2 | The scalar amplitude uses the scalar charge |
| `DMEL-Meta` in Velocity2 | The only pseudoscalar contribution is multiplied by the zero longitudinal coefficient |

The strange left and right charges remain active through their axial difference. Inactive coordinates stay in the parameter registry and cannot be selected. The VJP contracts the checked forward Jacobian with the supplied cotangent.

Positive checked values apply to the exact manifest, XML vector and retained rows. Checked ordinary derivatives apply to the 16 chiral interior rows. Nominal and other positive rows have no qualified derivative. `raw_prediction` exposes the unchanged pure outputs, including finite signed off-anchor estimates. `evaluate` separates malformed inputs, open kinematic zeros, unavailable derivatives at Q² boundaries, off-anchor results and nonfinite arithmetic. Checked composition preserves those statuses.

The adapter covers only the free stationary point measure. Finite bins, totals, nuclear suppression or motion, and PDG-mass derivatives have separate contracts. [Low-level model and seal](DARK_ELASTIC_PORT.md) · [Qualification report](../../audit/continuous-campaign-2026-11-09/elastic-strange-bardin-tranche/dark-elastic/REPORT.md)
