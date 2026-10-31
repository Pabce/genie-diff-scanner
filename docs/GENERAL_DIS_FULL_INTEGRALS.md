# General DIS: first full-support integral profile

The C12/proton muon-neutrino CC contribution at 10 GeV now passes full-support
value refinement and native finite-difference checks for all 27 represented XML
coordinates. This is an explicit fresh-total-density profile, with structure
PDF floor 0.91 GeV² and PDF-provider floor 0.86 GeV². It is not a complete tune or
the sum of proton and neutron contributions.

The result is **6.261113695246335e-10 GeV^-2**, including the six struck-proton
species multiplicity for C12. The native fresh-total flags disable the nuclear
structure correction and enable the appropriate nested charm behavior. This
is separate from a momentum-distribution fold and from the ordinary direct
electron differential-density contract.

## Numerical and derivative evidence

The [completed campaign](../audit/full-port-execution-2026-10-31/dis-general/full-CC-xml-qualified-v2/summary.json)
compares quadrature `(Q² order, x order, logarithmic panels)` of `(16,8,12)` and
`(24,12,24)`. Relative value change is 1.47e-9, and maximum parameter-scaled
gradient change is 3.05e-7, below gates 3e-7 and 5e-5 respectively. All 27 XML
coordinates pass two independent native finite-difference step sizes; the
largest scaled discrepancy is 1.18e-9 against the 3e-5 gate. Native densities are
evaluated at the exported moving quadrature nodes for every perturbed vector.
These numerical gates are neither rigorous error bounds nor model uncertainty.

A [stronger pure-rule diagnostic](../audit/full-port-execution-2026-10-31/dis-general/full-CC-refinement-diagnostic-v1/summary.json)
separates Q², x and panel refinement and reaches `(48,32,48)`. Earlier 4/6/8 and
12/16 comparisons that failed refinement remain in their original snapshots.
The accepted rule splits the outer onset/end intersections of the slow-charm
support. The structure-function threshold and Aivazis child threshold are
distinct. Roots have an implicit JVP, rather than derivatives through bisection
decisions. Independent polynomial elimination checks their completeness and
location in this bounded fixture; the 33-point bracket search has no global
completeness certificate for arbitrary inputs.

[Independent review](../audit/full-port-execution-2026-10-31/review-dis-full-CC/REPORT.md)
found no actionable issue within the declared profile. The
[isolated execution check](../audit/full-port-execution-2026-10-31/dis-general/full-CC-standalone-v1/result.json)
passes value, JIT, JVP and VJP without native libraries, native subprocesses or
reference-tree reads. The external GRV98 data are explicit hash-locked inputs.

## Native total distinction and source compatibility

This integral evaluates the separately qualified fresh-native-total **density**.
It does not reproduce or certify the native adaptive `Integral()` result.
[Native total diagnostics](DIS_NATIVE_TOTAL_CONTRACT.md) retain evaluation-cap
failures and an inconsistent status-zero EM result; those totals remain
unqualified numerical references. Default-floor profiles, other energies,
flavors, signs, currents, targets, bin/flux projections and nuclear folds require
their own evidence.

The compact density oracle is linked to the earlier detailed oracle by a
[bitwise 317368-node bridge](../audit/full-port-execution-2026-10-31/dis-density-batch/bridge.json).
Previously completed vectors were reused with their original identities.
The later optional stored-W partition extension leaves the
[fullCC value and all 27 gradients bit-identical](../audit/full-port-execution-2026-10-31/dis-general/full-CC-W-geometry-bridge-v1/summary.json),
and preserves both earlier direct CC bins and all 30 associated columns.
New active W partitions have independent constant-density and moving-jump
measure tests; this alone does not qualify KNO cross-section integrals.

`dis_native_total_integrals.integral` remains a raw numerical API. Callers must
refine values and relevant derivatives; it does not return an automatic error
certificate. It rejects assume-free/no-nuclear input flags because the selected
fresh-total profile owns those flags. Existing C12 source, gates and 36 fit
controls are unchanged.
