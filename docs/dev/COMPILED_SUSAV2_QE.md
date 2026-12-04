# Compiled named SuSAv2 QE

`genie_diff_scanner.core.susav2.compile_susav2_qe` exposes the existing general-target
SuSAv2 QE point and finite guard-(q0,q3) rectangle kernels through the frozen
`CompiledModel` value, full/selected Jacobian, JVP and VJP interface. Import it
directly; the existing core exports and C12 implementation are unchanged.
This is an adapter of the [reviewed named profile](QEL_SUSAV2_GENERAL_PORT.md),
not another physics implementation or complete tune qualification.

The algorithm is `genie::SuSAv2QELPXSec`, named configuration `SuSAv2`, with
`Model-Config=1` and the SuSA Fermi-momentum table. Native `Default`
construction fails on missing `Model-Config` under the pinned G21 XML
precedence; this adapter rejects it. CRPA, HF, PW, blended/hybrid dispatch,
native owning `Integral`, arbitrary target/table selection and full tune
composition remain outside this adapter.

## Explicit construction

The factory requires a typed `Interaction`, a typed `Measure`, the observable,
and a complete schema-1 manifest. It validates all structural declarations
before asset I/O. No native factory, environment-variable lookup, XML lookup,
repository audit read or native fallback runs in the library.

```python
from genie_diff_scanner.core.contracts import Current, Interaction, Target
from genie_diff_scanner.core.susav2 import compile_susav2_qe, POINT_OBSERVABLE
from genie_diff_scanner.models.qel_susav2_general import MEASURE

interaction = Interaction(11, Current.EM, Target(1000060120, 12, 6),
                          'QEL', 2212)
model = compile_susav2_qe(manifest, interaction=interaction,
                         observable=POINT_OBSERVABLE, measure=MEASURE)
points = [[1.0, 0.8264890010539, 0.8539830764932033]]
result = model.evaluate(parameters, points)
jacobian = model.jacobian(parameters, points)
value, tangent = model.jvp(parameters, points, direction)
value, adjoint = model.vjp(parameters, points, cotangent)
raw = model.raw_prediction(parameters, points)
```

Enable JAX x64 before construction. `parameters` always contains the complete
selected profile's continuous consumer identities. `free_parameters` chooses
operator columns; its default is all coordinates and it never shrinks the
physics input contract. JVP and VJP use direct JAX products and do not construct
a dense Jacobian. The exact replay manifests under
[replay-v1](../../audit/full-port-execution-2026-10-31/compiled-susav2-qe/replay-v1)
are explicit examples, with external assets referenced rather than copied.

The manifest contains exactly these top-level fields:

| Field | Required declaration |
| --- | --- |
| `schema_version` | `1` |
| `algorithm`, `configuration` | Exact named algorithm and `SuSAv2` above |
| `reference_profile` | Nonempty caller-provided provenance label; does not certify a domain |
| `selectors` | `{"Model-Config": 1, "FermiMomentumTable": "SuSA"}` |
| `parameters` | All active continuous coordinates and finite scalar defaults |
| `profile` | `target_pdg`, `probe_pdg`, `hit_pdg`, `kf_target_pdg`, `kf_reference_pdg`, boolean `qvalue_shifter`, `reference_q_value` |
| `constants` | Explicit `incident_mass`, `final_mass`, `alpha`, `fermi_constant` |
| `assets` | One record containing original `path`, exact `sha256`, `policy`, selected `kind` |

The typed interaction and profile identities must match. The target is C12 or
Ar40; probes are electron or signed neutrino CC, with the native weak selected
hit species. EM p/n remain separately requested contributions. The native
incoming electron mass must equal the positive outgoing electron mass; weak
incident mass is zero. Constants are explicit low-level inputs, not additional
XML fit coordinates or geometrically qualified derivatives.

## Measures and live dependencies

`POINT_OBSERVABLE` is `d2Sigma_dTl_dcostheta`. Rows are
`(energy_GeV, Tl_GeV, costheta_l)`, and the exact measure is
`qel_susav2_general.MEASURE`: GeV^-3 per nucleus for the selected hit species,
differential in outgoing kinetic energy and cosine. It is not per sr.

`BIN_OBSERVABLE` is `guard_q0_q3_bin`. Rows are
`(energy_GeV, guard_q0_lower_GeV, guard_q0_upper_GeV,
guard_q3_lower_GeV, guard_q3_upper_GeV)`, and the exact measure is
`qel_susav2_integrals.MEASURE`: GeV^-2 per nucleus in the finite rectangle.
This is a density projection, not GENIE's owning integral. The native guard
transfer and physical tensor transfer differ for a massive incoming electron;
the accepted kernel retains both and the live EM Q² boundary exactly.

The full selected continuous closure includes rate scale, CKM-Vud for CC or
EM-Q2-min for EM, selected target and reference removal energies,
non-C12 target/reference proton-record kF coefficients, and an optional
selected exact-target/default QvalueShifter coefficient. C12 shared removal
identities cancel algebraically and remain present. Ar40 actually selects the
Ca40 proton kF record (`1000200400`); the adapter rejects the apparent Ar40
lookup identity. Non-C12 scaling remains kF(C12)/kF(target), followed by weak
N/Z or EM Z/2,N/2 factors. There is no fitted normalization repair.

Only the three reviewed C12 tensor hashes are accepted, with the exact selected
EM proton/neutron role or weak `QE_Full` role. The only compatibility policy is
`g21_verified_zero_tail`, restricted by the existing reader to the two exact
truncated EM tensors; arbitrary malformed assets fail. `strict` remains valid
as an explicit policy and rejects those truncated files. Tensor-internal
physics and construction dependencies are fixed assets, not advertised as
XML-differentiable parameters.

## Status and numerical controls

The common compiled interface reports numerical availability, not native
reference qualification. It validates the raw component status and retains
finite signed densities. Invalid inputs, missing/mismatched assets, raw
unqualified/nonfinite values, genuine undefined derivatives and failed
quadrature do not become physical zeros. Required-component sums retain the
common fail-closed behavior.

`raw_prediction` returns the exact refined child `Prediction`, including its
`UNQUALIFIED` gradient certificate and NaN error estimate. `evaluate` maps only
the raw derivative *qualification* marker to common numerical availability;
it does not replace genuine derivative failures. The inherited Jacobian/JVP/
VJP gate rejects failed components and nonconverged results and checks finite
operator outputs. Computing AD at a new point or geometry does not enlarge the
saved native certificate.

For bins, `Numerics(order=4, relative_tolerance=3e-6,
absolute_tolerance=1e-30)` evaluates separate Gauss4 and Gauss8 kernels.
`order` is the coarse rule; the refined rule is twice that order. Value and
selected-operator differences must meet the explicit tolerances, and a coarse
component failure propagates. Reported errors are fixed-rule value differences,
not rigorous error bounds. Point evaluation has no quadrature estimate and
keeps NaN errors. General geometry partials, physical boundary coincidences and
arbitrary phase-space extensions remain unqualified.

## Bounded adapter evidence

The replay rehashes all 796 files linked by the existing integrity seal and
independent review: production sources, saved native records, assets, active
XML and loaded native images. It reuses the current actual-consumer EM cut
proof (`cut-point-proof-v2`) and bin XML campaign
(`split-integral-xml-v3`), excluding the superseded unrelated cut observer.
No new native science is generated.

Ten fresh isolated processes check the exact eight saved C12/Ar40 electron p/n
and signed-muon point profiles and two saved Ar40 optional-shifter bins.
Each checks compiled-interface value by ordinary call and outer JIT, full active
Jacobian, direct JVP and every output-basis VJP against the saved values and
Jacobian. The separate direct-value proof calls the existing
`prediction_kernel.__wrapped__` batch body for one C12 electron point and both
accepted bins. This is labelled **direct unwrapped batch evaluation**; it calls
the raw family body without the outer compiled batch and does not rerun AD. An audit hook blocks native imports,
process creation, reference/audit reads and undeclared native-tree reads;
only the exact declared tensor is allowed. Loaded images are checked too.
Both proof types use `python -I`, a minimal environment, and a fresh resolved
macOS temporary HOME/cwd. Per-profile atomic receipts bind inputs, sources and
compressed canonical results. A shared blocking compute lock, 20-second stdout
heartbeat and two-second release between profiles preserve fair scheduling.

Reproduce only these bounded checks:

```bash
.venv/bin/python -m pytest -q tests/test_compiled_susav2.py
.venv/bin/python scripts/validate_compiled_susav2.py \
  --out audit/full-port-execution-2026-10-31/compiled-susav2-qe/replay-v1
.venv/bin/python scripts/validate_compiled_susav2_values.py \
  --campaign audit/full-port-execution-2026-10-31/compiled-susav2-qe/replay-v1 \
  --out audit/full-port-execution-2026-10-31/compiled-susav2-qe/direct-values-v1
.venv/bin/python scripts/review_compiled_susav2.py \
  --campaign audit/full-port-execution-2026-10-31/compiled-susav2-qe/replay-v1 \
  --direct-values audit/full-port-execution-2026-10-31/compiled-susav2-qe/direct-values-v1 \
  --output audit/full-port-execution-2026-10-31/compiled-susav2-qe/review-v1.json
```

An identical replay resumes only hash-matching completed profiles; changed
sources require a new versioned directory. The read-only arithmetic review
reconstructs the projected operators and all 38 two-step native comparisons
(ten point and nine bin union coordinates), including actual cut readbacks,
without JAX/native reruns. The focused tests cover measure/discrete/interaction
mismatches, full closure despite selected fit columns, shared cancellation,
asset identity, signed values, invalid/physical-zero differences and coarse
component/refinement failures. Broader targets, new masses, all-flavor gradient
closure, general point/bin geometry, native total and complete tunes remain
separate work.

The ten compiled-interface profiles pass with maximum scaled value difference
7.68e-15, full-Jacobian difference 6.67e-14, JVP difference 5.65e-15 and VJP
difference 6.58e-14 against the sealed standalone records. The native finite
difference gates are unchanged (3e-6 for points and 3e-5 for bins). Sixteen
focused adapter tests pass. The adapter adds no native calls, event samples,
default-construction claim or tune qualification.
