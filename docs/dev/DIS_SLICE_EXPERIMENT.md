# Exact current-Q2 PDF slice and panel-refinement experiment

Date: 2026-10-30. CPU JAX x64, all 36 reviewed G21/EM/C12 XML controls live.
Native GENIE/scanner source and assets were read-only. The optional mechanisms
below have **not** earned promotion over the native production path.

## Exact PDF slice

`assets.grv98_slice.prepare(grid, q2)` resolves the current Q2 row of the native
ROOT triangular interpolant into two affine log-x pieces per cell.
`models.dis_slice.structure_functions_sliced(slice, p, c, x, q2, neutron)` uses
those pieces with the original live BY corrections. Call preparation inside
AD with `maximum(measured_q2, p.pdf_q2_min)` before mapping integration nodes.
A parameter-dependent slice must never be reused at a changed PDF floor.

The native `q2 <= 0.8 -> 0.80001` jump, upper Q2 clamp, x clamps, ROOT diagonal
orientations, knot selection and the original `u >= v` / `u + v <= 1` triangle
tie predicates are retained. This is an exact algebraic rearrangement within
floating-point precision, not PDF resampling. The general native implementation
remains independent. `SparseFold(pdf_mode='slice')` is optional; the atom still
uses its native path.

Tests cover all 36 structure-function and angular-node derivatives, moving
p/W derivatives, both nucleon species, live PDF-floor branches, triangle
crossings, clamps and knots. The real external grid also passed 2,439 boundary
samples. At its smallest x, derivatives are very large: the maximum absolute
PDF derivative difference is 0.0078125, within the checked relative tolerance
1e-10. This number is not an experimental cross-section discrepancy. Full-point
Jacobian differences are at most 6.34e-15 of the corresponding experimental error.

Warm compiled value-and-gradient timings:

| Calculation | Native | Sliced | Native/sliced |
|---|---:|---:|---:|
| 8,192 structure functions, including x/Q2 derivatives |0.828 ms|0.826 ms|1.002|
| 8,192 angular nodes and all adjoints |1.613 ms|1.741 ms|0.926|
| Full point 50 at current endpoint |21.79 ms|22.16 ms|0.984|
| Full point 120 at current endpoint |21.86 ms|21.78 ms|1.004|
| Full point 230 at current endpoint |21.75 ms|21.95 ms|0.991|
| Full point 230, Wcut=1.4 and R0=0.8 |26.32 ms|26.46 ms|0.995|

Thus no runtime gain was demonstrated. Repeated-Q2 source work is not evidence
that compiled code repeats it; the measurements are consistent with existing
compiler hoisting. Shared preparation is excluded identically. Other agents
could be active, so these bounded timings are not whole-fit performance claims.

## Individual-panel feasibility

`numerics.panel_refinement.select` is an experimental diagnostic. It accepts
lower/higher values and every Jacobian column for the same physical momentum
intervals. It replaces difficult intervals until the L1 sum of unrefined value
and derivative differences meets the allocated budget. This prevents both
cancellation and a value-only check from hiding a derivative discrepancy.

The bounded pilot compares p/W/phi rules (2,2,4) and (3,4,6), using identical
join-stride-4 partitions and selecting 23–24 complete physical intervals per
species at point 230. Both endpoint and moving-cut/R0 vectors are checked. In
the latter case, 11/23 proton and 12/24 neutron intervals need the higher rule.
Computing both current-vector Jacobians costs about 1.44 times an all-high
sample evaluation before panel selection, so it is not a runtime optimization.

This is a sample-only feasibility study, not a qualified full-point prediction.
The join partition and higher-rule residual need independent qualification
before production use. Adjacent-rule differences remain estimates, not rigorous
error bounds. Reusing interval decisions at later parameter vectors would need
a separately validated current-vector error guard; it is not implemented.
The earlier pure-stride refinement alias is not accepted as evidence of accuracy.

## Evidence and reproduction

[Compact evidence](../../audit/direct-round2-dis-2026-10-30/README.md) records source
hashes, rule/asset identities, individual timings and parity. The checkpointed
local drivers are `out/direct-round2-dis-2026-10-30/pilot.py` and `panels.py`;
they retain completed rows and emit progress while compiling/evaluating.

Run the bounded offline tests with:

```bash
.venv/bin/python -m pytest tests/test_grv98_slice.py tests/test_panel_refinement.py -q
```

The pilot's full-point slice was injected through the same live kernel contract
before the optional parent hook was added. A separate regression test checks
the actual `SparseFold(pdf_mode='slice')` parameter, node and shared adjoints.
