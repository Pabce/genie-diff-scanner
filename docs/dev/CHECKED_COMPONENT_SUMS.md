# Checked component sums

`genie_diff_scanner.core.checked_composition.compile_checked_sum` is an opt-in checked
wrapper for explicitly declared compiled-family recipes. It retains each actual
child `Prediction` before summing values or derivatives. Legacy
`core/composition.py`, `core/compiled.py` and accepted model kernels are unchanged.
No native interaction-list or tune closure follows from declaring a recipe.

## Contract

```python
from genie_diff_scanner.core.checked_composition import compile_checked_sum

model = compile_checked_sum(
    {"proton": proton_component, "neutron": neutron_component},
    required_components=("proton", "neutron"),
    parameter_bindings={
        "proton": {"XML-key": "shared-coordinate"},
        "neutron": {"XML-key": "shared-coordinate"},
    },
)
```

Bindings must cover every local coordinate, as in `compile_sum`; this schematic
example assumes each supplied child exposes exactly the displayed key. Equal
XML spellings remain independent unless explicitly bound. The constructor reuses
all existing checks for exact required inventory, duplicate native channels,
coordinates, units, normalization, target, probe and numerical policy.

`CheckedCompiledSum` subclasses `CompiledSum` and preserves its `labels`,
`components`, `bindings`, `operator`, parameter selection, measure and point
coordinates. Its public APIs have the same shapes:

- `evaluate`: component-first `(components, points)` values, value statuses,
  gradient statuses and refinement diagnostics, preserved from child APIs;
- `jacobian`: `(points, selected_coordinates)` for the total;
- `jvp`: total values and the requested pointwise tangent;
- `vjp`: total values and the requested selected-coordinate pullback.

Each compiled-family child must return exactly one `Prediction` row per point.
Nested sums and additional weighting semantics are not introduced here. Every
child is required. Signed finite values and physical zeros remain distinct from
invalid, unsupported, missing-asset, nonconverged, undefined, unqualified and
placeholder statuses. A failed value prevents a total, even if numerically zero.
A valid finite total can coexist with an unavailable derivative.

All child value and gradient availability checks run before differentiation,
including for zero directions, zero cotangents and empty coordinate selections.
Each child's local derivative is checked before component totals or shared
coordinate reductions. In particular, VJP coarse/fine failures cannot cancel
between required components or local coordinates subsequently bound to one
identity. JVP and VJP use the corresponding child operators; neither constructs a
dense Jacobian. Refinement checks apply to the requested JVP/VJP contraction,
as in the existing common operator contract; they do not certify every possible
unrequested direction or cotangent.

The wrapper never converts a raw child `UNQUALIFIED` status into numeric
availability. An adapter may separately define its own numeric status contract
from a raw native-qualification certificate; the wrapper preserves the adapter's
actual public `Prediction`. Native/scientific qualification metadata remain
separate from this numeric contract.

## Execution boundary

Public structure/status validation runs in Python outside JIT, as in
`CompiledModel`. Leaf numerical kernels may already be jitted. The inherited
`operator` is a raw numerical/structural descriptor: calling it directly bypasses
checked child-status propagation. An additional outer JIT of that descriptor is
not a JIT-compatible implementation of the checked public API.

This change does not retrofit all downstream observable wrappers. A consumer
that flattens components or directly calls numerical kernels must enforce its own
required-child availability and derivative checks. This package does not claim
that arbitrary QE/MEC combinations are nonoverlapping physical recipes or that
new family combinations have native-reference closure.

## Bounded validation

The selected evidence is
[`checked-component-sums/validation-v1`](../../audit/full-port-execution-2026-10-31/checked-component-sums/validation-v1/summary.json).
Twenty-five focused contracts passed: 18 new checked-composition cases and seven
unchanged legacy-composition cases. Synthetic checks include finite values with
unavailable gradient statuses; retained nonzero/NaN diagnostics; a coarse-only
unavailable derivative certificate; required failed zero values with zero or
canceling cotangents; component refinement failures concealed by shared-coordinate
sums; local-coordinate aliases; multiple point/coordinate axes; independent and
shared parameters; empty selected coordinates; and rejection of dense-Jacobian
fallbacks in JVP/VJP.

One isolated worker reused the actual saved GVLE `Default` anti-nue H1 recipe
from `observables/component_flux_mixture.py` and the original validation-v3
fixture. It evaluated the existing 59 energies (5–80 MeV support knots and
previously saved quadrature nodes), two required components and seven XML
coordinates, at the original inner order 64 (fine rule 128). The per-H1 unit
identity and native clamping semantics came from the existing recipe unchanged.

Checked and legacy component values/statuses/errors/totals, full Jacobians,
JVPs and VJPs were bitwise identical. All seven coordinate-basis JVPs and all 59
point-basis VJPs also agreed with the saved full Jacobian within the existing
`rtol=2e-11, atol=1e-30` operator gate. A signed multi-point cotangent passed.
The additional outer JIT of the already-jitted legacy numeric descriptor passed
the same gate (largest absolute difference `1.92e-27`); it is explicitly labeled
as a numeric-descriptor check, not an eager or checked-public-API execution.

The saved canonical native nominal component vectors agreed to
`9.462e-16` relative, below the inherited `1e-7` value gate. No new native
configurations, events or finite-difference campaigns were generated. This is
wrapper invariance on an existing bounded recipe, not new physics qualification.
The existing 29-configuration native campaign was not replayed.

The worker used Python `-I`, a resolved temporary `HOME` equal to its cwd, a
minimal pre-import environment, and guards installed before JAX/model imports.
Native-module imports, forbidden file/library accesses, process creation and
network activity were blocked; the receipt records no such attempts and no
native loaded images. JAX's two post-import environment defaults are recorded
separately from the enforced pre-import environment. Checkpoints are atomic and
hash-bound; the controller takes the shared blocking heavy lock, emits 20-second
health messages when needed and gives peers a two-second handoff.

An initial bytewise comparison helper attempted to view a noncontiguous NumPy
Jacobian column as bytes. The failed worker receipt, logs and both prior helper
sources are retained. The repair uses shape/dtype/`tobytes()` equality, with an
explicit hash-bound bookkeeping bridge permitting reuse of completed value,
outer-JIT and full-Jacobian checkpoints. Numerical kernels, inputs and gates were
unchanged; completed scientific units were not repeated. A NumPy-only saved-array
review independently reconstructs the final operator comparisons, saved native
baseline, source closure, guard evidence and resume provenance.

Reproduce the saved review without JAX/native execution:

```bash
.venv/bin/python scripts/review_checked_component_sums_saved.py \
  --output audit/full-port-execution-2026-10-31/checked-component-sums/validation-v1
```

The coordinator resumes verified checkpoints when inputs and source identities
match. Use a fresh versioned output directory for changed inputs or source:

```bash
.venv/bin/python scripts/validate_checked_component_sums.py \
  --output audit/full-port-execution-2026-10-31/checked-component-sums/validation-v2
```

The [free CCQE adapter](COMPILED_FREE_CCQE.md) now marks checked composition as
mandatory. `compile_sum` routes marked recipes through this status-preserving
wrapper; unmarked legacy behavior is unchanged. The final 49-test integration
run includes all previous composition tests and direct/summed boundary guards.

## Child parameter selections

Checked sums preserve each child's selected derivative coordinates. All represented
value bindings remain required, including inactive reads. Default global derivative
selection is the union of the selected child identities; an explicit selection
must be a subset. If a selected shared identity also binds an unselected dependent
leaf in another child, construction rejects the ambiguous recipe: explicitly
select that leaf in the child too. Proven `inactive_parameters` may be omitted
without losing a derivative contribution. This prevents a sum from silently
expanding selections or dropping part of a shared parameter's derivative.
Legacy unmarked `compile_sum` behavior is unchanged.
