# Bounded GVLE Default free-H inclusive total

This milestone composes **GVLE18_01a_00_000**, generator list **Default**,
electron antineutrinos (`-12`) on H1 ion `1000010010`, at **0.005, 0.02 and
0.08 GeV**. It is an ordinary inclusive total in **GeV^-2 per H1**, with a
leading component axis. It does not certify other energies, targets, probes,
generator lists, observables, or the full GVLE tune.

`genie_diff_scanner.models.tune_gvle.native_totals` is a native-free JAX composition of
the existing Strumia–Vissani IBD and mixed-current NuElectron kernels. The
six SV XML coordinates and the NuElectron Weinberg angle belong to separate
consumers. Their dictionaries remain separate even when names could coincide
in another tune. The IBD multiplicity is one proton; the electron multiplicity
is H1's Z=1. Each finite component receives the same zero clamp as
`GEVGDriver::XSecSum`. Required-child failures propagate into the total;
physical zeros, malformed input and unqualified numerical results remain
distinct. Raw fixed-order calls retain unqualified derivative statuses and
unknown errors: saved profile validation does not manufacture a general error
bound or silently promote arbitrary inputs.

The native reference constructs an actual `GEVGDriver` and exports its entire
interaction list, generator identities and recursive cross-section/integrator
registries. The expected channels are IBD through `IBDXSecMap/Default` and
`StrumiaVissaniIBDPXSec/Default`, and mixed-current electron elastic scattering
through `NuElectronPXSec/Default`. The campaign rejects a changed list. H1
has A=1: `Target::IsNucleus` excludes it from the CEvNS interaction enumerator.
CEvNS is therefore absent from the required component set, rather than assigned
a zero result after a calculation failure.

The native controls are preserved: SV's numerical `EpsilonMag=10`, its
`QELXSec/Default` adaptive integral (relative tolerance 0.001, GSL rule 3), and
`NuElectronXSec/Default` (relative tolerance 0.001 and the native 1e-6 y-endpoint
cuts). The pure SV integral uses independently refined 64/128-point quadrature;
NuElectron integrates its polynomial analytically on the native bounds.
Compiled formula constants and PDG phase-space masses are recorded separately.
Common XML entries not read by the selected formulas are not exposed as fake
active coordinates. Numerical/discrete controls are dispositions, not fit
parameters.

Run from this checkout after sourcing `/Users/pbarham/opt/genie-dev/setup_m5.sh`
and unsetting `GXMLPATH`, `GENIE_REWEIGHT` and `GENIE_PDG_TABLE`:

```sh
.venv/bin/python scripts/build_tune_gvle_reference.py
.venv/bin/python -m pytest tests/test_tune_gvle.py -q
.venv/bin/python scripts/validate_tune_gvle.py --output audit/full-port-execution-2026-10-31/tune-gvle-free-h/validation-v1
```

The campaign takes `out/full-port-heavy.lock`, prints health every 25 seconds,
and checkpoints each of fourteen coordinate/step checks. `DirectCampaign`
resumes verified native vectors using source, binary, library, PDG, active XML
namespace and resolved-file identities. A changed processing identity requires
a fresh output directory. Each invocation configures consumer-specific native
overrides before constructing any physics algorithm. No events are generated
and the pinned GENIE checkout is read-only.

The saved evidence contains every component and driver sum at all three
energies, 64/128-order value and full-Jacobian refinement, two native finite
difference steps for all seven controls, and raw eager/JIT/JVP/full-VJP arrays
from four isolated fresh processes. The latter remove the GENIE environment
and inspect the actual loaded image list. The VJP stores every output
cotangent basis, including the total rows, rather than checking only a scalar
contraction. Native numerical discrepancies retain their own disposition; the
campaign must fail its inherited gates rather than relax them.

The saved `validation-v1` campaign under
`audit/full-port-execution-2026-10-31/tune-gvle-free-h/` passed 29 fresh native
configurations. Actual enumeration contains two interactions, five algorithm
instances and three consumer edges, matching the declared recipe. Across all
components and sums, the largest native relative discrepancy is 3.42e-16;
64/128-order value refinement is 2.44e-16 and full-Jacobian refinement divided
by the nominal output is 8.55e-16. All fourteen native XML finite-difference
checks pass, with maximum derivative difference divided by the nominal output
1.824e-9 (gate 3e-6). Both step sizes retain all nine output rows, including
the three sums. Eager, JIT, JVP and full 9-by-7 VJP checks pass in isolated
processes with no native modules, images or forbidden reads. All source,
processing, library, native receipt and active XML identities were rechecked
after the campaign.

The [source review](../../audit/resume-tranche-2026-11-01/gvle-source-review.json) authorized the campaign. A subsequent [independent saved-results review](../../audit/resume-tranche-2026-11-01/gvle-results-review.json) recomputed all fourteen finite differences from the 29 native vectors, checked source/runtime/namespace identities and inspected all four isolated operator executions. It found no remaining issues in this bounded profile. The [profile acceptance record](../../audit/resume-tranche-2026-11-01/gvle-profile-acceptance.json) records this as the first accepted default-list tune profile. The original validation summary keeps its historical `passed_pending_independent_review` label; the separate review closes that step. Global nominal/full-XML tune lists remain empty.
