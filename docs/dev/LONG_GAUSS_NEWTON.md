# Longer constrained Gauss–Newton fit

The same four Sealock C12 spectra, 250 points and all 36 reviewed XML controls
reach **chi2 = 528.8371**, down **20.36%** from the previous ten-step result
664.0520. The selected path contains 100 recorded steps: 96 nonlinear
Gauss–Newton updates and four exact QE/MEC/RES normalization updates across
numerical restarts. The final chi2/N is **2.1153482**. No new data or priors were
introduced. This remains a point-spectrum fit using the released random errors.

The local-linear diagnostic is **chi2/nu = 528.8371/220 = 2.403805**, conditional
on keeping the active constraints fixed. All 36 controls remain fitted; the
rank of the constrained full-model sensitivity matrix is 30. The three profiled
normalizations are included in that matrix. Shared-parameter leverage allocates
the per-spectrum dof, rather than subtracting 36 separately from each panel.
Neither this diagnostic nor the run establishes a p-value or convergence.

| Beam energy (GeV) | Points | chi2 | Effective dof | chi2/dof |
|---|---:|---:|---:|---:|
| 0.961 | 60 | 106.9293 | 52.2253 | 2.0475 |
| 1.108 | 61 | 88.8359 | 53.9191 | 1.6476 |
| 1.299 | 65 | 125.2975 | 58.6058 | 2.1380 |
| 1.501 | 64 | 207.7743 | 55.2498 | 3.7606 |

![Selected descent](../../audit/long-gauss-newton-2026-10-30/safe/plots/long-descent.png)

![Final spectra and component contributions](../../audit/long-gauss-newton-2026-10-30/safe/plots/four-spectra.png)

## Why the native domain became tighter

An exploratory continuation reached chi2=531.5385 with Wcut=2.610801625 GeV.
Although its final numerical and sampled scanner checks passed, an intermediate
native KNO checkpoint disagreed on 125 rows, with maximum absolute suppression
difference 0.0190296. An identical-input replay gave the expected result.
**That higher-Wcut continuation is not promoted.** Its failure and replay are
preserved, rather than treating a successful retry as validation.

The locked GENIE source declares `fForceNeuGenLimit` in
`src/Physics/Hadronization/AGKYLowW2019.h:112`, reads it in `.cxx:410`, and does
not initialize it in either constructor or in `LoadConfig`. Its read can change
the maximum multiplicity from 18 to 10. The discrepant results agree with the
cap-10 calculation to 6.66e-16, while the identical-input replay agrees with
cap 18. This is an implementation defect in the native reference, not an XML
tuning degree of freedom. No GENIE or scanner source/library was changed.

For the current native masses, the first different multiplicity interval starts
at `Mn + 10*m_pi = 2.335267213 GeV`. The fit guard now requires
**Wcut <= 2.335267203 GeV**, a 1e-8 GeV inward margin. Below that threshold the
two prescriptions use identical multiplicity bins; above Wcut both normalized
histogram integrals are one because suppression is disabled. Thus this
restriction removes the observed cap dependence of the inclusive suppression
factor. It is a native-compatibility restriction, not a physics prior, and it
does not repair the uninitialized member or qualify exclusive hadronization.
The existing arithmetic/Gamma constraints remain in force.

We returned to the last saved point inside the new domain (selected global
step 69, old production local step 45, Wcut=2.297233704 GeV). Its 36 physical
parameters were explicit inputs to a fresh, independently requalified stage;
no old response cache, derivative, optimizer state or qualification was imported.
The 31 new recorded steps produce the selected result above. All earlier points
shown in the selected history also lie below the new cap. The discarded
higher-Wcut path remains separately labeled in the audit.

## Numerical rules and timing

The original ten-step rules failed the unchanged 5% whole-objective-gradient
refinement gate at step 15 (5.306%). Tightening only the join stride gave
11.022%; stronger RES alone still gave 5.100%. These failed checks are retained.
Both components needed stronger rules as the fit moved. A higher-order stage
passed, followed by an independently checked intermediate rule for the long run.

The selected final rule uses direct W-outer RES `(p,W,phi)=(3,16,6)` with all
native support intervals, scalar native-PDF DIS `(3,4,6)` with join stride 2,
and 256-point normalization. The paired reference uses independent p-outer RES
`(4,40,8)` and DIS `(4,4,8)` with join stride 1. These are explicit run options;
the generic default rules are unchanged. An additional full-data endpoint check
uses stronger DIS `(4,8,8)`, also stride 1. Float64, three local CPU workers,
moving boundaries, native spline construction and live parameter dependencies
are retained throughout.

| Selected path | Recorded step range | Recorded step work (s) |
|---|---|---:|
| Original rule, including prior fit | 0–15 | 67.48 |
| Stronger quadrature | 15–24 | 297.66 |
| Qualified intermediate rule | 24–69 | 539.63 |
| New native-domain continuation | 69–100 | 226.16 |
| Total selected path | 0–100 | 1130.93 |

The final stage's median nonlinear step took **7.27 s**. Its complete command
took **493.56 s**, including initial/periodic/final refinement and final products;
the subsequent independent validation took **162.27 s**. Recorded step work
includes the trials needed for those steps, but excludes setup and separate
checks. These are measured staged costs, not an uninterrupted 100-step wall
time. Discarded higher-Wcut work and failed numerical experiments cost additional
time; their commands, histories, logs and runtime receipts are retained.

Dotted lines mark the old endpoint (10), numerical-rule changes (15 and 24),
and the native-domain restart (69). They are not changes to the data. The
derived plotting history is explicitly not an optimizer checkpoint.

## Validation and interpretation

- All 36 finite-difference columns pass at three endpoint points, including
  inward one-sided Wcut/BY checks: maximum error **1.20e-9** random-error units.
  Three feasible full-model directions pass with maximum **1.70e-9**.
- Three profiled residual directions over all 250 points pass, maximum
  **1.24e-6** random-error units. Recombination agrees with direct full-model
  Jacobians within **1.07e-14** units; amplitudes were not frozen.
- Final paired refinement passes. The independent stronger all-250-point check
  has maximum component/column differences **4.62e-5 / 0.001794** random-error
  units, and a **0.2234%** whole-objective-gradient difference. Its chi2 is
  **528.836694**, only 0.000360 below the fitted-rule value. At three sensitive
  DIS points, the two stronger rules agree within **0.000295** derivative units.
  The original 0.02-unit and 5% gates were not relaxed.
- Five native KNO checkpoints pass: **8,260 evaluations**, maximum absolute
  difference **8.89e-16**. Independent cap-10/cap-18 calculations agree exactly
  on **8,310** sampled points including threshold neighborhoods. Native runtime
  identities remain locked to the audited installation.
- Separate scanner RES/DIS endpoint comparisons pass at three points, maximum
  relative discrepancies **0.00659% / 0.00322%**. This is sampled endpoint
  agreement, not a native full-spectrum or arbitrary-parameter proof.
- **50 focused regression tests** pass for driver continuation, native
  constraints and feasible derivative checks. All four final PDFs were rendered
  and visually inspected; data panels retain chi2/dof boxes.

The run stops at its step budget. The last ten selected steps reduce chi2 by
another **2.0770**; it is still improving. Wcut is at the new compatibility
limit, and BY-A/B are at their positive lower bounds. No interpolation branch
is active at the endpoint. DIS/NRB and other weak directions remain; fitting
36 controls to these four spectra does not establish 36 identifiable physical
measurements. The parameters, sensitivities and active constraints are saved.

## Reproduce or continue

The [audit index](../../audit/long-gauss-newton-2026-10-30/README.md) separates the
accepted fit from unpromoted exploration, with source/driver snapshots, native
receipts, all failed checks, timing and a SHA256 manifest. Executable and point
caches remain under ignored `out/`; external GENIE tables are not redistributed.

The final stage can be continued in its original local directory with the same
flags and a larger local `--steps` budget (31 is the saved endpoint):

```sh
JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
.venv/bin/python -u scripts/run_all_xml_fit.py \
  --preparation out/moving-cut-2026-10-30/preparation-v2 \
  --out out/long-gauss-newton-2026-10-30/safe/fit \
  --start-parameters out/long-gauss-newton-2026-10-30/safe-start-parameters.json \
  --steps 61 --workers 3 --optimizer adaptive-gauss-newton \
  --profile-normalizations --batch-size 1 --join-strides 2 1 \
  --res-w-rules out/long-gauss-newton-2026-10-30/res-w-tighter.json \
  --quadrature-rules out/long-gauss-newton-2026-10-30/quadrature-production.json \
  --compilation-cache out/direct-round2-2026-10-30/jax-cache
```

This exact continuation verifies source, input and numerical identities and
reuses the saved optimizer state. Do not run the original experiment launchers
over their receipts. For a fresh directory, `--start-parameters` deliberately
resets the controller and requalifies the current model; `--start-from` is the
stricter source-matched mechanism for changing numerical rules only. Every
accepted step and trial controller state is saved, with periodic stdout and
full-data refinement. New endpoints require the same independent derivative
and native checks before promotion.
