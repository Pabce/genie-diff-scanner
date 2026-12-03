# RES cumulative integrals

`observables.res_cumulative` prepares the parameter-independent part of the
continuous C12 RES fold. At evaluation time it retains the live histogram
probabilities, vector form factor, Omega coefficients, resonance normalization,
Wcut and resonance-width caps. The native zero-momentum atom is evaluated
separately with its original sharp support conditions.

This is numerical quadrature of the implemented physics, not a fit or surrogate
in parameter space. A prepared plan is not by itself a qualified prediction.
Both its value and its derivative must pass current-parameter refinement.

## Factorization and support

For species `s`, native momentum bin `b`, resonance `r` and Omega basis `k`,
store an unnormalized cumulative integral `C[s,b,r,k](U)`. Evaluate it at

```
U[r] = min(Wcut, mass[r] + width[r] * min(nwidth[index[r]], nwidth[general]))
```

and multiply by the live native histogram probability, Omega power and inverse
native resonance normalization. The vector-mass form factor and RES scale are
common factors at fixed electron kinematics. Neither the primitive upper bound
nor the normalization is detached from differentiation. The coefficient arrays
retain 26 structurally nonzero entries per species; omitted entries are exactly
zero in the angular decomposition and checked separately in tests.

At fixed W, the off-shell support inequality is inverted analytically to a
single momentum interval. Defining `B=Ma+q0`, `C=B²-q3²`,
`D=(Ma²+Mr²+2 Ma q0-Q²-W²)/2`, its endpoints are

```
p_low  = abs(D*q3 - B*sqrt(D²-C*Mr²))/C
p_high =     (D*q3 + B*sqrt(D²-C*Mr²))/C
```

for `C>0`, `D>0` and nonnegative discriminant, and empty otherwise. The interval
is clipped to each exact native bin before momentum integration. This removes
the discontinuous bin-entry mask from the inner quadrature. W knots split at
all bin-edge support crossings and the W+ stationary point. Cubic Hermite
interpolation uses cumulative values and independently integrated endpoint
densities, so its derivative approximates the physical boundary integrand.
Interpolation introduces a controlled numerical approximation; it does not
smooth the model's cut.

## API and validity

```python
coarse = prepare_point(params, point, coarse_dir, Settings(8, 3, 8, 6))
fine = prepare_point(params, point, fine_dir, Settings(16, 4, 12, 8))
coarse_fold = CumulativeFold(bound, coarse, normalization=256)
fine_fold = CumulativeFold(bound, fine, normalization=256)
receipt = compare_levels(coarse_fold, fine_fold, z, data_sigma, limit=0.005)
```

The settings arguments are W subdivisions per support piece, momentum order,
W integration order and azimuth order. The sigma and returned cross section
must share units: the fold returns nb/(GeV unit cosine), so data in nb/(sr GeV)
require multiplying their errors by `2*pi`. Derivative errors are with respect
to the fit's scaled coordinates. The level difference is an error estimate,
not a rigorous bound or a model uncertainty. Failed refinement must trigger
more accurate evaluation or an explicit nonconverged result.

`CumulativeFold.evaluate` follows `SparseFold`'s `[RES, DIS]` convention, with
the DIS entry zero. All selected fit coordinates remain available; controls
which belong only to another component have an exact zero RES derivative.
Prepared plans validate the remaining fixed inputs. Changing a density shape,
nuclear mass, resonance mass/physical width or common constant invalidates a
plan. Such inputs can be supported by rebuilding or extending the
factorization; they cannot silently receive a zero derivative from this plan.

The full observable caller remains responsible for native parameter bounds,
KNO feasibility, nonsmooth atom/cap/cut equalities and complete component
acceptance. Q² below the configured cut produces a physical zero, while
malformed point input and mismatched dependencies fail explicitly.

## Preparation and storage

Plans are stored per point, with each species' density and area batches flushed
before their progress receipt advances. Interrupted preparation resumes from
those batches. Point coordinates, numerical settings, fixed inputs and relevant
implementation hashes are locked in `identity.json`. Completed NPZ files have
a SHA256 receipt; stale or changed products are rejected. The receipt remains
`prepared_unqualified`, because qualification depends on the live parameter
vector.

Compiled functions take plan arrays as dynamic arguments and are shared across
points with matching shapes and bound fit specification. Arrays therefore do
not become separate embedded constants in hundreds of compiled closures.

The three-point qualification used 5.69 MB for the coarse NPZ and 11.14 MB for
the fine NPZ per point, or approximately 4.21 GB for both levels at 250 points.
These sizes exclude partial preparation files, JAX buffers and compilation
caches. Combined preparation took 2.63–2.97 s per point during the final pilot;
the separate full-dataset driver records actual production preparation costs.
Warm fine value-plus-gradient evaluations took 1.01–1.34 ms per point. These
are component timings, not a claim about complete fit-step timing.

## Validation receipt

[The frozen pilot receipts](../../audit/res-cumulative-2026-10-30/README.md) compare
three positive-Q² dataset points at 12 parameter vectors each against direct
quadrature with the independent legacy angular implementation and Jacobian
contraction. The reference rule is momentum 3, W 28, azimuth 6 and resonance
normalization 256. The tested vectors include the previous fit's initial and
final states, moving Wcut, each width control, nonnominal R0 and a combined
cut/radius/width change.

All 36 comparisons passed the 0.005-sigma value-and-gradient refinement
criterion. The largest fine-vs-reference errors were 0.000279 sigma in value
and 0.000462 sigma in any scaled derivative. All 36 coordinate finite
differences at the endpoint and combined challenge passed for each point;
the largest discrepancy was 4.14e-9 sigma. The focused unit tests also cover
support inversion, exact coefficient sparsity, dependency rejection,
checkpoint reload, invalid input and the zero-Q² physical zero.

These tests establish the pilot, not qualification of every subsequent fit
vector. Current-parameter refinement remains required in production.

The subsequent [full 250-point audit](../../audit/local-structural-2026-10-30/README.md)
records the actual preparation: 490.34 s and 3.21 GB of final plans, smaller
than the pilot extrapolation because some points have less support. Both
ten-step fits use current-vector two-level qualification and pass independent
direct refinement and native endpoint checks. The driver retains a direct
adaptive fallback for a future vector that fails the primitive comparison.
