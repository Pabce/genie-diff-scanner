# Compiled QE/MEC full-domain subset

The independently accepted profile is Ar40 electron EM scattering at 1 GeV:
named `SuSAv2QELPXSec/SuSAv2` Model-Config 1 proton and neutron responses,
plus inclusive `SuSAv2MECPXSec/Default`. Each integrates the complete outgoing
domain of `MECXSec/Default` with its live controls and physical support.

| Required component | Cross section, GeV^-2 per nucleus |
| --- | ---: |
| QE proton | 0.25287914305176495 |
| QE neutron | 0.020348669248039665 |
| Inclusive MEC | 0.043042090915534216 |
| Checked subset | 0.3162699032153389 |

The three additional weights are one. QE already contains Z/2 or N/2, and
MEC contains its target scaling. The compiler rejects missing, duplicate or
misidentified roles and inconsistent values for shared configuration consumers.
Seven coordinates per child form an eight-coordinate union: six shared
consumers and the two distinct owning QE/MEC scale parameters. Sharing follows
full algorithm/configuration/key identities, not coincident numerical values.

All 20 actual isolated operators pass: direct evaluation, JIT, full Jacobian,
matrix-free JVP and VJP for each component and their checked sum. The independent
review reconstructs the global derivatives from actual child Jacobians and
pullbacks, with every required row valid before summing. Forty-two focused tests
also pass. No native density calculation was repeated for this interface work.

`compile_susav2_qe_total`, `compile_susav2_mec_total`,
`compile_qe_mec_subset` and `bind_subset_parameters` are defined in
[`tensor_totals.py`](../../src/genie_diff_scanner/core/tensor_totals.py). Inputs are explicit
typed interactions, measures, manifests and numerical settings; only the
declared original tensor assets may be read by the isolated operators.

Raw gradients retain `UNQUALIFIED` and NaN error estimates. The compiled layer
reports numerical availability through n4/n8 value and derivative checks; this
does not promote the raw physics certificate. These differences are empirical
convergence diagnostics. The bounded fixture inherits its independently accepted
native-density values and derivatives; arbitrary energies, targets, weak currents,
optional shifters or maps, the stochastic owning `Integral`, and complete tunes
remain outside this certificate. RES/DIS and other channels are absent from this
subset.

The outer energy batching changed from `vmap` to `lax.map` so inactive conditional
panels remain skipped. The old source and experiments are preserved; actual
mapped QE Jacobian and subset JVP pilots have bitwise-equal values and operators,
with measured execution improvements of 4.50x and 3.68x. A later JIT observer
incorrectly broadcast the raw flat component vector against component rows.
Only its comparison reshape was corrected: 17 completed results were retained,
and three remaining modes used a separately identified observer. The failed
comparison and original timeout remain inspectable.

Evidence: [root acceptance](../../audit/continuous-campaign-2026-11-02/tensor-total-adapter-review/acceptance.json),
[independent saved-result reconstruction](../../audit/continuous-campaign-2026-11-02/tensor-total-adapter-review/operator-result.json),
[candidate manifest](../../audit/full-port-execution-2026-10-31/compiled-tensor-totals/v2/candidate-final-manifest.json).
