# Adaptive Gauss–Newton and component-scale profiling

These are numerical optimizer modules. They do not change the physics,
GENIE compatibility constraints, quadrature acceptance rules or fitted parameter
scope. The fit runner remains responsible for evaluating qualified residuals,
projecting onto its native domain and recording every expensive trial.

## Trust-region interface

`inference/gauss_newton.py` preserves `direction(residual, jacobian, radius=2.)`.
The richer `solve` interface returns the step, selected damping, numerical rank,
metric norm, predicted reduction and whether the radius binds:

```python
metric = gauss_newton.sensitivity_metric(jacobian)  # optional; identity is valid
proposal = gauss_newton.solve(
    residual, jacobian, state.radius, metric=metric, damping=state.damping)
candidate = project(current + proposal.step)
actual_step = candidate - current
predicted = gauss_newton.predicted_reduction(residual, jacobian, actual_step)
```

Residuals and Jacobians must already be whitened by the chosen data errors. The
objective and predictions use **mean squared residual**, matching chi2/N. The
SVD solve avoids forming normal equations and handles numerical rank deficiency
with a minimum metric-norm step. A zero column remains present and receives a
zero step; it is not removed from the parameter interface.

The optional sensitivity metric is the RMS whitened column norm with a floor of
one. It restricts sensitive directions without dividing a weak R0 column by a
tiny number. It cannot enlarge any coordinate's allowed displacement relative
to the existing scaled-coordinate Euclidean radius. The choice is an optimizer
policy to benchmark, not a changed objective or a promise of faster convergence.

After a feasible, qualified trial, update the serializable controller:

```python
decision = trust_region.assess(
    state, residual, jacobian, actual_step, trial_residual,
    metric=metric, step_damping=proposal.damping)
state = decision.state
if decision.accept:
    current = candidate
```

`State.to_dict()/from_dict()` preserve radius, damping and acceptance/rejection
counts across resume. `Assessment.to_dict()` includes actual/predicted
reductions, rho, actual metric norm and reason. Defaults accept a positive
improvement with rho >= 0.1, shrink the radius for rejection or rho < 0.25, and
expand for rho > 0.75 only when the **actual projected step** uses at least 80%
of the current radius. Damping rises after poor agreement and falls after good
agreement. `Policy` makes all these controls explicit.

Passing `trial_residual=None` records an invalid trial and shrinks the region.
Nonfinite residual values are also rejected. A wrong shape is an input error.
No result of a native constraint or numerical-accuracy failure may be passed as
a valid residual merely because its values are finite.

Very small predictions cannot support a meaningful rho. The default
`prediction_floor` is `64*eps*max(1, mean(residual**2))`; the caller can add an
independently qualified numerical error floor through `Policy`. A positive
prediction below that floor gives `prediction_below_precision`, no ratio and
no radius/damping change. The runner can check this before evaluating another
expensive objective. This is a stopping/accuracy signal, not proof that the
physical fit converged.

## Three nonnegative physical scales

`inference/variable_projection.py::solve` handles

```
residual(q,a) = A(q) a + o(q) - y,  a >= 0.
```

For this fit A has the **unit physical scale** QE, MEC and RES predictions;
o is DIS and any other explicitly unprofiled contribution. Scale columns,
offset and target must be whitened consistently. The three physical scales
remain fitted: they are solved at every outer point. All 33 other current
controls remain outer coordinates. A zero component scale must not be used as
a divisor when extracting unit responses; evaluate/recombine the unit-scale
bases using the runner's verified linearity/cache contract.

```python
profile = variable_projection.solve(
    basis, target, offset,
    basis_jacobian=basis_jacobian,    # (data, 3, 33)
    offset_jacobian=offset_jacobian) # (data, 33)
```

The result supplies physical scales, residual, objective, zero-bound mask,
numerical rank, KKT gradient, branch status, residual Jacobian and coefficient
Jacobian. Enumerating eight active sets is inexpensive for three scales and
avoids introducing a solver dependency. The implementation supports at most
ten scale columns to bound that enumeration. It currently handles only
nonnegative lower bounds. Other bounds or priors must be represented explicitly
or rejected by the caller; the solver must not silently ignore them.

For the free columns F, stationarity is `A_F.T @ residual = 0`. Differentiating
this equation gives

```
D = dA @ a + do
da_F = -(A_F.T A_F)^-1 [A_F.T D + (dA_F).T residual]
dr = D + A_F da_F.
```

The implementation evaluates this expression through an SVD, including the
residual-dependent term. Merely projecting D perpendicular to A_F omits that
term and gives an incomplete residual Jacobian when the fit is imperfect.
The derivative of a strictly bound scale is exactly zero on that local branch.

Strictly positive free scales, strict complementarity of zero-bound columns
and full column rank of A_F are required for these coefficient derivatives.
Rank-deficient or changing-active-set solutions retain their values but return
`differentiable=False`, an explicit status and both Jacobians set to `None`.
The runner can use its full 36-coordinate constrained GN path there. It must
not replace missing derivatives with zeros. Nonunique scale solutions choose a
deterministic minimum-norm representative only for reporting the value.

For a profiled step, form rho using the 33-coordinate profile residual/Jacobian
and actual projected outer displacement. The coefficient derivatives are
already included. For fallback full-model GN, use the full 36-coordinate
Jacobian and displacement. Final full-parameter covariance/dof diagnostics need
the full physical-model Jacobian, rather than treating the three fitted scales
as fixed or subtracting only 33 parameters.

## C12 evaluator wrapper

`inference/profiled_c12.py::ProfiledEvaluator(evaluator)` integrates the solver
without changing physics kernels or the underlying point-cache contract. Its
`objective(z, gradient=True)` returns the same four items as the existing
Evaluator: loss, full-coordinate gradient, four-component values and the full
36-column component Jacobian. These values are evaluated at `last_z`, whose
three physical amplitudes have been profiled. The returned Jacobian is the
ordinary full-model derivative at that point, not a zero-filled reduced Jacobian.

`last_outer_jacobian` separately exposes the whitened profiled residual Jacobian
in the order of `outer_indices`. It is `None` when the active/rank branch is not
differentiable. `last_solution` retains the coefficient solve and
`last_unit_z` identifies the underlying unit-response evaluation. The receipt
records input, unit and reconstructed parameter vectors/hashes, normalization
names/values, active bounds, rank and the linearity-check result. On gradient
calls, each amplitude column is checked to affect only its own component and to
equal the unit response times its fit-coordinate scale before recombination.

The wrapper recognizes canonical BoundFit parameter paths as well as XML names.
It rejects unsupported normalization bounds/priors. It never divides a component
value by its old scale, so zero input amplitudes are safe. Its forwarded
`evaluate` method remains the underlying, unprofiled point evaluation; use this
at explicit `last_z` for direct recombination and numerical-refinement checks.
No profiled result is written under a unit-response cache key.

An exactly zero fitted scale uses the existing `scaled_bounds` convention: the
first representable scaled coordinate inside the lower bound. The receipt keeps
the exact NNLS scale, represented physical scale and coordinate nudge separate.
Values/full-model derivatives are recombined with the represented scale. This
preserves the existing guard without relaxing its box test or changing the
mathematical zero-bound active-set decision.

## Bounded tests and pilot

The focused unit tests cover rank-deficient trust directions, non-amplification
of flat columns, projected-step predictions, controller growth/rejection,
serialization, invalid inputs, strict zero-scale branches, rank/active
transitions and exact finite differences of the profiled residual/scales.

```bash
.venv/bin/pytest -q tests/test_gauss_newton.py \
  tests/test_trust_region.py tests/test_variable_projection.py tests/test_profiled_c12.py
.venv/bin/python scripts/check_profiled_optimizer.py \
  --out out/profiled-optimizer-new --trials 20
```

The synthetic pilot has three nonnegative scales and two nonlinear coordinates.
It reduced its mean squared residual from 42.7721 to 0.00500226 using 11 accepted
trials and one rejection with the identity metric. An optional sensitivity metric
reached the same result in eight accepted trials without rejection. Both stopped
at the prediction precision floor and obeyed their synthetic constraints. This
is a mathematical behavior check, not a C12 convergence or physics-timing claim.
The pilot writes source identity, every completed trial and resumable controller
state. Source-locked receipts live in `audit/profiled-optimizer-2026-10-30/`.

A real C12 check at the preceding GN endpoint used rows 50, 120 and 249. It
exercised a strictly active QE=0 bound, with fitted MEC/RES scales 1.272675 and
1.261900. Recombination agreed with a fresh direct evaluation at the reconstructed
full vector to 5.99e-16 random-error units in values and 9.91e-16 in all 36
component-Jacobian columns. Profile residual finite differences for RES-Mv and
removal energy differed by at most 5.20e-10 error units; native compatibility
passed. This bounded test checks the wrapper and its active branch, not the
statistical adequacy of fitting only three observations.

```bash
.venv/bin/python -u scripts/check_profiled_c12.py \
  --fit out/all-xml-structural-2026-10-30/gauss-newton \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/profiled-c12-new-check
```
