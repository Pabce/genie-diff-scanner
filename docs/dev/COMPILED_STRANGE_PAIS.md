# Checked Pais strange-QE density

Compile `genie::PaisQELLambdaPXSec/Default` with `compile_model` and
`observable="dSigma_dQ2"`. Use the immutable
[stationary manifest](../../config/compiled-strange-pais-stationary.json) or the
[assume-free manifest](../../config/compiled-strange-pais-assume-free.json).
The manifest names the DeltaS, BBA07 and dipole children, disables transverse
enhancement, and records the native `QELXSec/Default` integrator selector. It
pins the Fermi constant and PDG or BBA07 masses. This differential graph needs
no data files. Its integrator selector is provenance for the owning algorithm.

```python
from genie_diff_scanner.core import Current, Interaction, Target, compile_model
from genie_diff_scanner.core.contracts import load_model_manifest

spec = load_model_manifest("config/compiled-strange-pais-stationary.json")
interaction = Interaction(
    -14, Current.CC, Target(1000060120, 12, 6), "StrangeQE",
    hit_pdg=2212, native_channel="hyperon_pdg=3122",
)
model = compile_model(
    spec, interaction=interaction, observable="dSigma_dQ2",
    free_parameters=("CabibboAngle", "SU3-F"),
)
points = [[2.0, 0.2], [2.0, 1.0]]
parameters = spec["parameters"]
prediction = model.evaluate(parameters, points)
jacobian = model.jacobian(parameters, points)
```

Each row gives the hit-rest beam energy in GeV and positive-spacelike Q² in
GeV². The density is in GeV⁻⁴ per dQ². The selected hit is a stationary
nucleon. C12, Ar40 and Pb208 predictions carry the native hit-species
multiplicity, with units per nucleus. The assume-free bit uses one scattering
center. A literal bare proton or neutron without the bit carries the native
zero center count. The three native hyperon identities are Σ⁻ (3112, neutron),
Λ (3122, proton) and Σ⁰ (3212, proton). Explicit wrong-hit rows preserve the
native process zero. Both current enums and six signed neutrino probes are
represented. The outgoing lepton mass is selected by flavor for CC and zero
for NC.

Pais tests the strict hit-rest energy threshold and retains the native density
beyond the customary angular or upper Q² boundary. Above threshold on a
matching hit, negative Q² reports `UNSUPPORTED`. Below threshold or on a
wrong hit, the raw process/threshold zero takes precedence after input
validity. The raw kernel also clamps its response at zero. A valid positive
row or a fixed XML-independent process/threshold/count zero permits checked
XML derivatives. Other clamped zeros retain `UNQUALIFIED` derivative status. Checked operators
bypass the numerical response on fixed-zero rows, including a subthreshold
energy so small that its squared value underflows.
`raw_prediction` retains the original status, including
`UNQUALIFIED` for the raw gradient of otherwise valid rows.

All 43 XML coordinates are required for value evaluation. The Λ channel reads
only proton elastic combinations, so its 14 neutron BBA07 coefficients and
neutron magnetic moment are represented inactive. They remain finite validity
inputs. Both Σ channels select all 43 by default. Explicit subsets retain
their requested order, and an empty selection has zero tangent and empty
Jacobian columns or adjoint. Checked composition preserves the child status
and activity contract.

Native comparisons cover the sealed 1,305 density records and the original
two-step 43-coordinate stencils at twelve positive C12 CC points. The checked
operator receipts retain the complete forward Jacobian, JVP and reverse-mode
VJP arrays on those points. At Λ points the 15 inactive entries in the
all-coordinate comparison are exact structural zeros. The numerical
derivative domain follows the fixed-geometry regularity checks above, with
native derivative evidence limited to the twelve recorded points. Independent
kinematic derivatives, nuclear averaging, other form-factor graphs, finite
integrals, the owning native total and tune-wide closure are outside this
interface. See the [original density seal guide](STRANGE_PAIS_PORT.md).
