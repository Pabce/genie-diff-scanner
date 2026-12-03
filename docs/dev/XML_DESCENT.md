# Expanded XML descent on the four C12 spectra

The subsequent [moving-Wcut continuation](MOVING_WCUT_FIT.md) removes this
trial's 1.69-GeV example bound. The historical results below remain unchanged.

The 2026-10-30 experiment expands the original eight controls to eleven without
adding data. It uses the generic fit specification and exact prepared physics
from [the XML milestone](XML_PARAMETER_CATALOGUE.md). This is a numerical fit
diagnostic, not an accepted tune or a reproduction of the student's optimum.

## Selection and matched control

The additions in [the specification](../../config/xml-fit-example.json) are
`KNO-Alpha-vp`, `KNO-Beta-vn` and `RFG-NucRemovalE@Pdg=1000060120`. Their nominal
values are 0.4, 1.42 and 0.020 GeV. The final 250-step values are 0.411100,
1.385503 and 0.018351 GeV. AGKY multiplicity and the cached DIS join are rebuilt
inside AD; the removal energy moves the MEC tensor coordinates. It is inactive
in the current remnant-mass RES/DIS prescription. No microscopic tensor physics
or hard-coded constants were added to the free fit.

Both runs use the same 250 Sealock points, nominal start, random-error objective,
common-coordinate scales and bounds. There are no priors or normalization
nuisances. The three extra scales are 0.04, 0.142 and 0.002 GeV; these condition
the optimization and are not uncertainty statements. The control specification
is the first eight entries of the expanded one. Each run has 250 accepted steps.

| Fit | chi2/N, step 50 | chi2/N, step 250 | Final chi2 | Conditional nu_eff | chi2/nu_eff |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight controls | 4.534915 | 3.545274 | 886.319 | 244 | 3.632453 |
| Eleven controls | 4.471709 | 3.461342 | 865.336 | 241 | 3.590604 |

The nominal chi2/N is 10.912565. The expanded trial improves chi2 by 20.983
relative to the matched control, but neither run is converged: the projected
gradient norms at step 250 are 0.6002 and 0.2796, respectively. These are
fixed-budget optimizer endpoints, not a likelihood-ratio significance test.

Both runs hit the explicit example bound **Wcut >= 1.69 GeV**. This is a fit
restriction, not a physical threshold. The prepared-domain floor is lower,
1.686635997 GeV; crossing that floor requires the general moving-boundary path.
Further unconstrained optimization is not established by these results.

## Validation and identifiability

Each fit checks component predictions and every scaled derivative against
independent (4,48,8) and (6,96,12) quadrature, with BW normalization order 256.
All three initial checks, 50 periodic checks and the final check pass the
0.02-random-error budget. The maximum expanded scaled-gradient discrepancy
over these checks is 0.002984 error units. Whole-loss finite differences pass
at the start and endpoint, using steps 1e-4 and 1e-5 in scaled coordinates.
At the Wcut bound a second-order inward stencil replaces a central stencil;
the final maximum absolute derivative discrepancy is 2.93e-6.

The full whitened residual Jacobian has rank 10 for eleven controls and rank 7
for eight, unchanged for relative SVD thresholds 1e-10, 1e-8 and 1e-6.
DIS and NRB still enter only through their product. The KNO-alpha column has
cosine alignment 0.9779 with those scale columns; exposing it does not make it
independently well measured. No parameter uncertainties are claimed.

For the displayed dof, the Wcut column is removed and the shared-fit projection
is formed from the remaining identifiable directions. Thus global dof are
250-9=241 and 250-6=244. This is a **local-linear approximation conditional on
active bounds held fixed**, not exact constrained-estimator dof or a p-value.
Each panel receives N_g minus its share of the projection trace. The full,
unconstrained Jacobian diagnostic is also retained in `fit-quality.json`.

| E [GeV] | Expanded chi2 | Conditional nu_eff | chi2/nu_eff |
| --- | ---: | ---: | ---: |
| 0.961 | 213.930 | 57.580 | 3.715 |
| 1.108 | 132.632 | 58.866 | 2.253 |
| 1.299 | 142.147 | 63.672 | 2.232 |
| 1.501 | 376.627 | 60.882 | 6.186 |

The [spectra](../../output/pdf/xml-descent-2026-10-30/four-spectra.pdf),
[objective history](../../output/pdf/xml-descent-2026-10-30/chi2-history.pdf) and
[parameter history](../../output/pdf/xml-descent-2026-10-30/parameter-history.pdf)
were rendered from the saved arrays; the actual PDF renders were inspected.
Panel boxes include chi2, nu_eff and their ratio. Point predictions and random
errors are still the observable contract; finite-bin/acceptance integration,
experimental covariance and synthetic closure remain outstanding.

## Timing and checkpoint recovery

The expanded median scalar loss/gradient call is **7.84 ms**, versus 7.75 ms
for eight controls, on the M5 Pro CPU with JAX x64. The eleven-control accepted
steps consumed 8.26 s cumulatively, including their backtracking evaluations,
but excluding setup, history I/O and periodic refinement. The control consumed
8.46 s by the same measure. These are not complete end-to-end wall times.

Both independently prepared quadrature levels were reused after hashing all
500 point files and verifying the original preparation source/dependencies.
The historical `prepared_c12.py` AST is identical outside the audited evaluation
functions; every other original source dependency is byte-identical. The new
API also reproduces the saved nominal predictions. Original physics preparation
cost about 509 s and was not repeated. Each final invocation took about 36 s to
verify/load/assemble the saved nodes, plus 2.15-3.46 s lowering/compilation.
Plans occupy 7.48 GiB; the final runs peaked near 11.8 GiB RSS.

The first 50-step expanded run completed normally and is preserved separately.
Continuing exposed a driver defect at the box boundary: unconstrained steps
made the line search shorten every coordinate as Wcut approached its bound.
The final central finite difference then crossed the bound, and strict JSON
serialization rejected its NaN. The saved physics checks passed; incomplete
continuations are retained. The repaired driver projects trial steps onto the
box, tests Armijo decrease using the actual feasible displacement, and uses
feasible finite differences. Regression tests exercise a constrained quadratic
whose other coordinate must continue moving along a boundary.

Both final runs resume the last saved, freshly revalidated checkpoint; they do
not restart from nominal. The histories therefore include a short pre-repair
plateau. Migration verifies data, assets, specification, fixed parameters,
orders, JAX version, original preparation identity and existing physics sources.
The recorded final-invocation fit wall times (5.40/5.11 s, including periodic
checks) cover only the resumed portions. They must not be reported as the full
250-step wall time. The cumulative accepted-step timers above remain valid.

## Reproduction and evidence

Run from the repository root with the external assets and the saved preparation
described in [FAST_C12_FIT.md](FAST_C12_FIT.md). A new invocation of the repaired
driver applies projected steps from the start; it need not reproduce the old
pre-repair plateau. The benchmark currently accepts the certified exact strategy;
other XML selections must use the general preparation interface.

```bash
.venv/bin/python -u scripts/benchmark_xml_fit.py \
  --seed out/fit-optimization-2026-10-30/trial-v5 \
  --spec config/xml-fit-example.json --out out/xml-fit-new --steps 250

uv run --no-project --with matplotlib==3.11.2 python scripts/plot_sealock_fit.py \
  out/xml-fit-new --out output/pdf/xml-fit-new
```

Repeating identical arguments with a larger step budget resumes the saved
history. `--resume-from` supports explicitly recorded driver-only checkpoint
migration into a fresh output directory. Failed checks stop the run, and the
resume point must pass refinement and reproduce its saved loss before proceeding.
Every accepted step is checkpointed and printed; preparation emits progress.

The compact [evidence snapshot](../../audit/xml-descent-2026-10-30/README.md)
contains both final runs, the completed 50-step expanded snapshot, identities,
Jacobians, predictions, validation receipts, tests and a hash manifest. Large
quadrature caches remain local. GENIE and scanner sources were not modified.

Before increasing the data volume, the next useful experiment is to remove the
redundant DIS/NRB coordinate and resolve the Wcut fit restriction, validating
the general moving-boundary path wherever the prepared support condition fails.
Then add further XML controls in groups selected by their actual dependencies.
