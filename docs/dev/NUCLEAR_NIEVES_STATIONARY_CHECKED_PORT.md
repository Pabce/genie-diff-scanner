# Stationary Nieves numerical acceptance helper

`models/nuclear_nieves_stationary_checked.py` is a separate paired-rule
wrapper for the unchanged no-RPA and RPA stationary angular kernels. It is
under structural verification. It does not extend their physical domains,
establish native equivalence at another state, average an initial nuclear
state, or reproduce the owning native Monte Carlo Integral.

`assess_integral` accepts explicit coarse/fine quadrature orders, requiring
`fine > coarse >= 2`, and returns both raw predictions and their comparison.
`checked_integral` returns just that checked prediction. The reported absolute
difference is a numerical estimator, not a rigorous integration bound or a
model uncertainty. A successful value check retains generic gradient status
`UNQUALIFIED`, including at physical zero. An undefined derivative from either
rule is retained. A malformed child takes precedence over a signed or otherwise
unqualified child; missing assets and unsupported inputs retain their distinct
statuses. Neither a nonfinite successful value nor a nonzero value mislabeled
physical zero can pass.

`assess_coordinates` separately accepts a caller-bound raw profile evaluator,
a one-dimensional coordinate vector, unique static names and positive scales.
The evaluator must map those coordinates into every intended live input and
return a component-first `Prediction` at the requested order. The helper checks
every resulting Jacobian column at the current point. It preserves component
and point axes and appends the coordinate axis; cancellation among components
does not hide a failed comparison.

For each column the derivative difference is multiplied by the supplied
coordinate scale. Its tolerance is the absolute derivative budget plus the
relative budget times the larger of the scaled fine derivative magnitude and
the fine value magnitude. This handles both nearly inactive parameters and a
zero value with a nonzero derivative. `coordinate_status` reports numerical
acceptance only for the named first derivatives; the enclosed prediction's
generic gradient status remains unqualified. Second derivatives, nonsmooth
topology changes and the correctness of a caller's coordinate map are not
certified by rule agreement.

Six structural tests use independent analytic moving-endpoint polynomial
integrals, an underresolved exponential at zero amplitude, malformed inputs,
mixed failed children and explicit undefined-derivative statuses. They do not
evaluate a nuclear cross section or add a native qualification claim. Wider
profile acceptance still requires the source and native evidence described in
the [no-RPA](NUCLEAR_NIEVES_STATIONARY_PORT.md) and
[RPA](NUCLEAR_NIEVES_STATIONARY_MEDIUM_PORT.md) reports.
