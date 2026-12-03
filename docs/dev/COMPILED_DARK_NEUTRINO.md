# Checked dark-neutrino interface

The common compiler binds `genie::BertuzzoDNuCOHPXSec/Default` to the two
explicit four-element mixing profiles in `config/compiled-dark-neutrino-*.json`.
Both plain JSON dictionaries and `load_model_manifest` immutable declarations
are accepted. The compiled nominal vector is copied from the declaration, so
later caller mutations cannot move its qualification certificate.
Use `Interaction(14, Current.EXOTIC, Target(1000060120,12,6), 'DarkNeutrinoCoherent')`.
There is no hit-nucleon or outgoing-channel selector. The target mass, fine
structure constant and Engel length conversion are explicit pinned inputs.
The common dark-neutrino mass is shared by model, PDG threshold and integration
limits; independent consumer overrides are unsupported by this interface.

| Observable | Input row | Output |
| --- | --- | --- |
| `dSigma_dEout` | `[energy_GeV, outgoing_dark_energy_GeV]` | GeV⁻³ per nucleus |
| `Q2_bin` | `[energy_GeV, Q2_lower_GeV2, Q2_upper_GeV2]` | GeV⁻² per nucleus |
| `native_range_integral` | `[energy_GeV]` | GeV⁻² per nucleus |

Density references cover C12, Ar40 and Pb208 with all six signed neutrino
flavors. Integral references cover C12/Ar40, both muon-neutrino signs, energies
1/4 GeV and either Q²=[.02,.2] GeV² or the full native outgoing-energy range
with its Q²≤1 GeV² cap. These are integrals of the ordinary checked density.
The literal `COHDNuXSec/Default` total skips process and kinematics checks and
has a distinct numerical procedure; its separate evidence is not mapped onto
this refined interface. `literal_default_total` is rejected explicitly.

All eight scalar XML coordinates remain represented: kinetic mixing, alpha,
neutrino/mediator masses and `Dark-Mixings2-0` through `Dark-Mixings2-3`.
With forced unitarity, the fourth element is derived from the first three;
its stored input remains required and nonnegative but inactive for derivatives.
Without forced unitarity, the selected flavor and fourth element are active;
the other two flavor elements are inactive. Thus the active selections contain
seven or six coordinates. Unsupported, inactive, duplicate or injected
selections fail explicitly. Jacobian, JVP and forward-Jacobian VJP preserve
the selected order, including empty selections. Energy, endpoint and independent
consumer-mass coordinates remain separate from the XML API.

Qualification is tied to exact manifests, active nominal vectors and recorded
rows. Raw finite values remain inspectable outside that domain; positive
off-anchor values are unqualified and cannot supply checked derivatives.
Inactive input changes preserve qualification only while raw validity checks
pass. Physical zeros, invalid inputs, unsupported form-factor geometry and
negative diagnostics remain distinct. The unchanged raw kernels retain
unqualified gradients and NaN error estimates.

The checked integral uses live shifted-log-Q² nodes and the exact
dEout=dQ²/(2M) measure. Four panels and orders 16/32 are fixed, with value gate
2e-7 and parameter/value-scaled derivative gate 2e-6; tighter gates are allowed.
These refinement checks are numerical diagnostics, not rigorous error bounds.
The complete density reference has 324 native rows; operator validation has
48 positive density rows and 32 ordinary integrals. All 1,280 scalar XML native
finite-difference comparisons, including inactive zero columns, are reconstructed
from saved stencils. Full and selected public operators execute anew without
loading GENIE or ROOT. No new native calculations are needed.

The native base XML's three-element mixing vector is not silently extended:
the pinned loader reads a fourth element even in the unitarity branch. These
explicit reference profiles also retain the documented optional-build PDG
extension conditions. General geometries, literal native totals, independent
mass consumers and complete dark tunes remain separate work.

[Underlying density and integral evidence](DARK_NEUTRINO_PORT.md)
