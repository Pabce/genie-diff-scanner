# Explicit component flux and target-number observables

`genie_diff_scanner.observables.component_flux_mixture.compile_component_flux_mixture`
accepts explicit `CompiledModel` or `CompiledSum` children. Each required target
recipe is supplied exactly once. Output rows have `(target, component)` labels;
components are retained through all value and derivative checks. The API does
not infer missing channels or qualify a native tune. Existing single-family
[flux observables](FLUX_MIXTURE_OBSERVABLES.md) are unchanged.

A sum operator's first interaction is only anchor metadata. The new compiler
inspects every actual leaf's probe, target, coordinates, units, normalization,
measure and consumer binding. All leaves within one target must name that target.
Across targets, units, normalization, coordinates, kind and probe must agree.
Different processes/currents are explicit channels; a single channel cannot mix
native and full-support observables. Duplicate channels within a target fail.
The caller remains responsible for nonoverlap and channel completeness.

Default physics identities are `('physics', target, child_coordinate)`; a sum's
child coordinate already identifies its consumer. Explicit target-level bindings
can share or rename identities. Equal XML spellings do not imply sharing.
Experimental identities remain `('flux', knot_index)` and `('target', label)`.
Abundances count units of the child's declared normalization, never mass fractions.

The normalized result is the target-number average of each component's integral
against the declared piecewise-linear flux, divided by the exact trapezoidal
flux area. Both denominators retain live differentiation. Independent flags
remove either normalization. Unnormalized flux requires differential `flux_units`;
its result retains child units, that explicit flux unit, and the GeV integration
factor. An unnormalized target ensemble reports `per_declared_ensemble`.

Before any experimental weight or sum, every leaf is evaluated at both outer
rules, and every local physics derivative must converge at each node. Separately,
each leaf's integral against **each individual flux hat basis** must converge,
including its full physics Jacobian. These moments contain no flux heights or
target abundances. Zero-flux panels, zero target weights, omitted derivative
coordinates and cancellation between channels cannot hide unresolved moments.
The weighted rows and selected derivatives are then checked independently before
summing. JVP and VJP preserve the same component checks; VJP checks separate
component contributions before accumulating a shared-coordinate pullback.

Fixed flux knots and fixed explicit support breaks define the incident-energy
quadrature. No moving threshold is inferred or frozen. Children own their actual
total/bin support and inner numerical rules. Refinement diagnostics are not
rigorous error bounds, and host structural validation is outside end-to-end JIT.

# Restricted GVLE H1 native-total recipe

`compile_gvle_h1_native_sum(ibd_spec=..., nue_spec=...)` is restricted to the
Default SV IBD and Default NuElectron algorithms, anti-nue on H1 ion1000010010.
It preserves SV's total and NuElectron's **native-total** endpoint cuts. As in
`GEVGDriver::XSecSum`, it clamps each finite child total to zero before any sum
or flux integral; nonfinite values remain failures. All six SV XML coordinates
and the NuElectron Weinberg angle remain separate consumer coordinates.

The normalization identity is explicit: one H1 nucleus contains exactly one
free proton and one electron. SV's per-free-proton contribution therefore equals
its contribution per H1 with factor one. Only this restricted recipe adapts that
metadata; it never relabels a general per-nucleon nuclear result. NuElectron
already supplies the Z=1 per-nucleus native total. The original family adapters
and accepted [GVLE total](TUNE_GVLE_FREE_H_PORT.md) are unchanged.

The bounded pilot uses fixed knots `[.005,.02,.08]` GeV, heights `[1,2,.5]`,
H1 number abundance 3, and both normalized and unnormalized exposure results.
The entire support is above IBD threshold. The seven XML controls vary, while
masses, thresholds, knot positions and numerical/discrete controls remain fixed.
The single-target normalized abundance derivative is exactly zero; the exposure
case checks its nonzero derivative and explicit units. The normalized one-target
factor is encoded as exactly one, avoiding roundoff cancellation in reverse AD.

After sourcing `/Users/pbarham/opt/genie-dev/setup_m5.sh` and unsetting GXMLPATH,
GENIE_REWEIGHT, GENIE_PDG_TABLE and conflicting configuration overrides:

```sh
.venv/bin/python -m pytest tests/test_component_flux_mixture.py tests/test_flux_mixture.py tests/test_composition.py -q
.venv/bin/python scripts/validate_component_flux_mixture.py --output audit/full-port-execution-2026-10-31/component-flux-mixtures/validation-v3
```

The new script uses the unchanged actual GVLE driver oracle. It verifies the
complete native channel list, graph, consumer registries, clamp sum and driver
sum at matched nodes, then checks each component before any total-scale gate.
Predeclared gates retain native relative 1e-7, outer value relative 2e-8,
full-Jacobian refinement 2e-6 of each component's nominal value, and two-step
native XML finite differences 3e-6 of each component's nominal value. The two
steps are 5e-5 and 1.25e-5 times `max(abs(parameter),.1)`.
Independent finite linear flux moments supply the flux/abundance derivatives.
The production 8/16 outer rules have independent 16/32 pure refinement; inner
SV 64/128 rules also have independent 128/256 refinement.

Each expensive unit takes the shared blocking heavy lock, releases it and waits
two seconds for peers. Twenty-five-second health output and identity-bound native,
pure-rule and coordinate checkpoints make progress resumable. Canonical native
gzip vectors and receipts are retained; successful redundant raw attempts are
removed only after their canonical archive hash verifies. Incomplete attempts
remain available for inspection. Five `-I` operator workers use fresh temporary
working directories and HOME, minimal environments, file/import/process/network
guards, and actual loaded-image inspection. Eager/JIT/full-Jacobian/JVP/full-VJP
results retain both component rows and their sum.

Independent root readback has accepted this bounded evidence. This finite numerical
flux profile is separate from native full-total qualification and cannot imply
full GVLE tune, other probes/targets, other flux supports, or moving-threshold
coverage.

The [v3 candidate](../../audit/full-port-execution-2026-10-31/component-flux-mixtures/candidate-v3.json)
completed 29 native configurations, each with 59 saved rows, and all fourteen
two-step XML checks. All five guarded modes and 25 targeted tests pass. The
[NumPy-only reconstruction](../../audit/full-port-execution-2026-10-31/component-flux-mixtures/validation-v3/saved-evidence-reconstruction.json)
independently rebuilt every native finite difference and the experimental
flux/abundance algebra from canonical requests and compressed vectors. Maximum
native discrepancy is 2.63e-16; the largest finite-difference difference divided
by its own component nominal is 1.814e-9 (gate 3e-6). Selected-to-independent
outer value/Jacobian refinement is below 7.51e-16 / 1.58e-15 of component nominal.
Normalized abundance derivatives are exactly zero in all five guarded modes;
exposure derivatives remain nonzero. Source-v1/v2 attempts and coordinator
repairs are retained with hash-verified bridges. V3 reuses the same canonical
native vectors and recomputes all pure/derivative/operator evidence after the
exact normalized-abundance algebra correction. The [root acceptance](../../audit/continuous-campaign-2026-11-02/component-flux-review/acceptance.json) records the completed independent saved-results review; no full-tune qualification is claimed.
