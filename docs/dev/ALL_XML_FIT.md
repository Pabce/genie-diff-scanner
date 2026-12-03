# All supported G21 XML controls on the four C12 spectra

This is a functionality experiment on the existing 250 Sealock points, with
all **36 reviewed, implemented continuous XML controls** selected together.
It is not a claim that every setting in every GENIE tune is differentiable.
Discrete choices, inactive controls, unreviewed service mappings and table
internals retain their explicit catalogue status. There are no fit priors;
the input uncertainties are the released diagonal random errors.

The current [optimized live path](ALL_XML_OPTIMIZATION.md) retains this scope
and reduces median three-worker step time from 70.89 to 11.03 s. The result
below is the pre-optimization baseline; its source identities remain archived.

## Live implementation

`config/xml-fit-all-supported.json` selects the complete capability ledger:
Wcut; RES normalization, Mv, Omega and three width limits; DIS/NRB scales;
the eleven BY coefficients; PDF-Q2min and LowQ2CutoffF1F2; six KNO coefficients;
four low-multiplicity weights; QE/MEC scales; C12 removal energy; and NUCL-R0.
Scale factors in this file define optimizer coordinates, not uncertainties.

The earlier prepared eleven-control density cache cannot be reused when BY,
width limits or NUCL-R0 are free. `observables/sparse_c12.py` instead evaluates
live quadrature. The host selects interval indices at the **current** parameters.
JAX recomputes their boundaries, nodes, weights, nuclear normalization, resonance
normalizations, PDF interpolation and native joining spline. The Jacobian is
the chain rule of explicit kernel derivatives and moving-node derivatives.
No response values, physical derivatives or parameter-dependent measures are
frozen. Separate RES and DIS partitions avoid evaluating resonance amplitudes
on every DIS spline interval. The native histogram, sharp cuts and interpolation
rules remain unchanged.

The PDF implementation maps Q2 <= 0.8 to 0.80001. The run therefore starts
PDF-Q2min at 0.80001, with the same prediction as nominal G21, and uses its
smooth branch above 0.8. The lower bound 0.800000001 excludes the discontinuity;
this is a branch convention, not a measured parameter uncertainty. All points
in this dataset have Q2 < 0.8; the constant branch below 0.8 supplies no new
predictions beyond the nominal-equivalent starting point.

## Execution and checks

`run_all_xml_fit.py` performs projected L-BFGS with a scaled-coordinate trust
radius, the existing native KNO arithmetic constraints, and direct evaluation
of proposed native spline/MEC branches. It does not smooth jumps or extrapolate
cached spectra. Every evaluated point is checkpointed under its parameter-vector
hash; run identities lock source, assets, data, settings and driver. Accepted
steps are checkpointed separately and resume from their saved gradients.

Two quadrature levels check every component and all 36 scaled derivatives over
all 250 points, initially, every five accepted steps and at the endpoint. The
threshold is 0.02 of each point's released random error. The cheaper validated
level drives the optimization. Additional feasible finite differences check
all 36 columns at three points, with one-sided stencils at active boundaries.
The initial RES order-12 trial failed at 0.023 error units and is retained;
production uses order 20 against order 28. Failed checks are not accepted as
converged calculations.

The native endpoint adapter is built to a separate binary and applies NUCL-R0
to `CommonParam/NUCL`, as the scanner actually reads it. Native KNO validation
includes the four fitted multiplicity weights as well as alpha/beta/Levy/Wcut.
GENIE and the scanner repositories are read-only throughout this work.

The plots retain shared-panel local-linear effective dof, conditional on any
active constraints, and report chi-square and the denominator in every data
panel. Weak or redundant directions are reported through the Jacobian rank;
selecting 36 controls does not imply 36 identifiable parameter combinations.

## Reproduce

From the existing verified local assets and data:

```sh
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/all-xml-fit-new --steps 10 --workers 3
.venv/bin/python -u scripts/check_all_xml_gradients.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --fit out/all-xml-fit-new --step 0
```

The native checks require the locked GENIE runtime (`setup_m5.sh`) with inherited
XML overrides cleared. `build_nuclear_reference.py --output-name nuclear_all_xml`
preserves the previous reference binary. `check_all_xml_endpoint.py` validates
RES/DIS separately at three saved data points; it does not replace a full native
scan of the dataset or a covariance-based scientific tune.

## Baseline result before optimization

The [saved audit](../../audit/all-xml-fit-2026-10-30/README.md) records ten accepted
steps: chi2/N **10.912582 -> 4.075780**, global chi2 **1018.944918**, and
local-linear nu **216** (rank 34), giving chi2/nu **4.717338**. No constraints
are active at the endpoint. The optimizer is still descending; no convergence
or parameter-uncertainty claim is made. NUCL-R0's local gradient is negligible,
and DIS/NRB remain degenerate through their product on this support.

Total recorded accepted-step work is **950.74 s**; median time after enabling
three concurrent point calculations is **70.89 s/step**. This full live path is
substantially slower than the earlier specialized eleven-control cache.
Preparation, refinement and native qualification are separate costs. The first
accepted checkpoint was resumed when threading was enabled; its completed work
was retained. Threaded and serial values/Jacobians agree exactly at three points.

Initial, five-step and endpoint value/gradient refinement pass on all 250 points.
All 36 columns pass feasible finite differences initially and finally at three
points. Native KNO checks pass at steps 0, 4 and 10, including fitted low-
multiplicity weights. The endpoint's scanner comparisons pass independently
for RES and DIS, with maximum relative differences **0.005790%** and
**0.002439%** respectively. The PDF plots have been rendered and inspected.

Only source-compatible caches can be resumed. A new experiment should use a
fresh output directory. Run identities retain the parent identity/history hash.
The old baseline cannot be resumed using the optimized sources. Use the fresh
run commands in [ALL_XML_OPTIMIZATION.md](ALL_XML_OPTIMIZATION.md), or retain the
baseline implementation and exact identity when continuing that old run.
