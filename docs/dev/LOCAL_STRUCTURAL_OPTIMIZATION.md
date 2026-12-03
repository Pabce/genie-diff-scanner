# Local structural optimization of the 36-control fit

This round keeps the same 250 Sealock points, 36 free XML controls, float64 CPU
runtime, native GENIE constraints, random-error objective and parameter bounds.
GENIE and scanner sources remain read-only. GPU, remote and custom-kernel work
is excluded. See the [approved plan](NEXT_OPTIMIZATIONS.md).

## Numerical changes

`SparseFold` can fuse the moving geometry with the scalar kernel pullback.
The previous explicit geometry Jacobian and a staged VJP remain selectable
references (`--derivative-mode jacobian|vjp|fused`). Every endpoint, quadrature
weight and shared quantity retains its derivative. Host topology is rebuilt
at the current vector. The fused mode processes a whole padded point/species;
its `chunk` sets padding granularity rather than bounding the full working set.

`angular_c12` contracts hadronic energy coefficients against three angular
moments. The original finite-electron-mass boost, azimuth support and positivity
semantics remain. The certified DIS branch explicitly rejects a nonempty
support region requiring x/y clamps; it does not silently extrapolate the
factorization. `--angular-mode legacy` retains the reference calculation.

[RES cumulative primitives](RES_CUMULATIVE.md) integrate fixed physics inside
the native momentum bins. R0 weights, scales, Mv/Omega, width normalizations,
width caps and Wcut remain live, including the derivative at the moving upper
limit. The p=0 atom remains exact. Lower/upper preparations use 8/16 W pieces,
respectively; the upper is the prediction. At every new parameter vector,
`QualifiedRES` requires both component values and every derivative column to
agree within 0.005 of the point's random error. Failure invokes independently
refined direct RES. Nonfinite physics is an error, not a refinement estimate.
Changing a declared fixed dependency invalidates the preparation.

The x-ordered DIS prototype computes live structure functions on a shared x
rule and handles the native histogram and moving cuts. It is available through
`--dis-x-rules`, but remains experimental because its validated rule is slower
than the factored direct fold. The native PDF interpolator and 300-knot joining
spline remain intact. A further primitive factorization is a research proposal,
not part of the production prediction.

`AdaptiveFold` chooses a local rule using current-vector component values and
all derivative columns. `--adaptive-dis` enables it in the fit; it is optional
because checking multiple rules costs more than the present validated coarse
DIS rule. The initial pure-stride ladder exhibited a derivative alias and was
replaced by one that also refines W and azimuth. Independent stronger-rule
validation remains necessary: adjacent-rule differences are estimates, not
rigorous bounds. Value-only calls still check derivative accuracy and upgrade
current shared snapshots when necessary.

Dataset-wide refinement still compares every component and column with direct
higher-order quadrature initially, every five steps and finally. It now also
requires the loss-gradient discrepancy to be below 5% of the reference gradient
norm. Approaching stationarity therefore tightens the effective accuracy
requirement; a failed check stops the run with its checkpoints preserved.

## Driver, optimizer and provenance

The default optimizer remains projected L-BFGS for implementation comparisons.
`--optimizer gauss-newton` adds a damped least-squares direction with a trust
radius in scaled coordinates. It uses all 36 columns and a minimum-norm solve
for numerical degeneracies. Both optimizers use the same native projection,
smooth-branch handling and Armijo acceptance test. A short run is a functionality
and timing experiment, not a claim of convergence or parameter identifiability.

Preparation checkpoints each point/species/batch and prints progress. The fit
locks source, driver, runtime, data, assets, numerical choices and preparation
manifest hashes. A point checkpoint is accepted only with its qualification
receipt; the NPZ is written last as the commit marker. Resume requires the same
driver as well as the same model. Large preparations and evaluation caches stay
under ignored `out/`; compact identities and validation evidence belong in audit.

## Reproduction

```sh
.venv/bin/python -u scripts/prepare_res_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/res-fit-new
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --res-preparation out/res-fit-new --out out/structural-new/fit \
  --steps 10 --workers 3 --validate-only
.venv/bin/python -u scripts/check_all_xml_gradients.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --fit out/structural-new/fit --step 0
.venv/bin/python -u scripts/check_all_xml_directions.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --fit out/structural-new/fit --step 0
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --res-preparation out/res-fit-new --out out/structural-new/fit \
  --steps 10 --workers 3
```

Repeat column/directional checks at the endpoint, compare all 250 values and
Jacobians at the previous run's exact vectors with `check_all_xml_optimization.py`,
and run native KNO and independent scanner component checks. For the optimizer
comparison use a fresh output and `--optimizer gauss-newton`; report time to a
common validated objective separately from per-step throughput.

The [completed audit](../../audit/local-structural-2026-10-30/README.md) records
175 passing tests and both ten-step endpoints' numerical/native checks. The
same-optimizer median is 5.26 s for fused direct evaluation and 2.83 s with RES
primitives, compared with 11.03 s previously. Preparation takes 490 s and
3.21 GB of final plans; it pays back after about 202 warm evaluations relative
to the new direct path. Direct Gauss-Newton reaches chi2/N=3.722758 in two
steps and 10.34 s of accepted work. Prepared Gauss-Newton reaches 2.761811 in
ten steps and 39.68 s. Neither run claims convergence. Preparation, compilation,
refinement, native validation and cache replay remain separate from fresh
physics evaluation and accepted-step times. Plot panels retain chi2/dof boxes.
