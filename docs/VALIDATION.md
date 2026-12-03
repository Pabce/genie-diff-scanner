# Validation contract

## Tune-first contract (2026-11-30)

This replaces per-family heading closure as the acceptance rule. A channel of a
tune passes when the four checks below pass. A tune passes when every channel
in its generator list passes or carries an explicit `unsupported` reason. The
tune-by-channel grid is in [TUNE_STATUS.md](TUNE_STATUS.md). The same checks
applied to lepton spectra, with the scanner's fold as the kernel reference, are
in [SPECTRA.md](SPECTRA.md).

| Check | What is compared | Default tolerance | Expected cost |
| --- | --- | --- | --- |
| 1. Kernel | Ported kernel against the native GENIE kernel at 200 or more random in-support points, at nominal parameters and at three or more vectors with every active continuous parameter jittered | 1e-6 relative, with an absolute floor of 1e-9 of the kernel's peak | One native process, seconds to minutes |
| 2. Integral | This library's production quadrature against the same rule with twice the nodes per dimension | 1e-3 relative | Seconds |
| 3. Derivative | Autodiff Jacobian against central finite differences of this library; JVP/VJP dot-product identity | 1e-4 of the largest entry in each column; 1e-8 for the identity | Seconds |
| 4. End to end | Total cross section against GENIE's own spline for the tune, or the scanner's double-differential spectrum for electrons, over an energy grid and the standard targets | 1% | Minutes; one `gmkspl` run per tune if no spline exists |

Rules for applying them:

- Check 1 at jittered parameters validates the parameter wiring. Together with
  check 3 it replaces native finite differences. If a jittered comparison
  fails, perturb one parameter at a time to find the miswired one.
- Check 2 selects the cheapest rule that meets the tolerance, and that rule is
  the production rule. The 1e-3 default matches GENIE's own setting
  (`QELXSec` uses `gsl-relative-tolerance` 0.001; `NewQELXSec` uses 1e-4 with a
  500-throw nucleon average).
- If check 4 fails with checks 1 and 2 passing, the cause is composition,
  routing, units, support, or a limitation of the native integrator. Find out
  which, once. A native limitation gets one line in the status grid.
- The tolerances are defaults. A channel may use a different one with a
  one-line reason in the status grid. Near zeros and thresholds the absolute
  floor governs.
- Make native references with `validation/native_spline.py`, which runs
  `gmkspl` with `GXMLPATH` cleared. The usual environment script sets
  `GXMLPATH=$GENIE/config`, which GENIE searches before the tune directories:
  the root `CommonParam.xml` then shadows the tune's own and tuned values are
  silently ignored (5% on a test of 2026-11-30). Any earlier native comparison
  of a tuned or non-default configuration made with that variable set used
  root parameter values.
- `native_spline.py --set KEY=VALUE` regenerates GENIE's spline at perturbed
  parameters. Comparing it with this library's total at the same values is
  check 1 in integrated form (`validation/g18_10a/jittered_check.py`): it
  catches a parameter that is ignored, mis-scaled or routed to the wrong
  consumer, at the 1e-3 level rather than 1e-6.
- The standard matrix is muon neutrino and antineutrino (plus electron flavours
  and electrons where the tune supports them) on free nucleons, C12, O16, Ar40
  and Fe56, at 10 to 20 log-spaced energies across the tune's stated range.
- The C12 electron-scattering gates below are unchanged for that benchmark.

Lessons from closing the first seven tunes (2026-11-30), now built into the
scripts:

- Compare with GENIE at its own knots, never by interpolating a spline. A
  response that turns on between knots (a q3 cut, a threshold) interpolates
  wrongly by several 1e-3 even in a ratio of two splines with the same knots.
  `validation/spline_knots.py` reads a spline at its knots.
- Move a parameter in the file GENIE actually reads for that channel:
  `CommonParam.xml` or the XML of the channel's own algorithm chain. A copy of
  the same key in another algorithm's file (MAID's `MaxNWidthFor*Res`) moves
  nothing; a key GENIE reads with `GetParamDef` and finds nowhere must be
  inserted into the reading algorithm's parameter set. Otherwise the native
  side does not move and the check reports a wiring error that is not there.
- Where GENIE averages over thrown nucleons (nuclear QE through NewQELXSec, and
  the empirical MEC built on it) single knots scatter by 0.5 to 2% even in a
  ratio, and by 5 to 10% just above threshold. Judge those by the
  cross-section-weighted mean deviation, sum(port)/sum(GENIE) - 1 over the knots
  below `IntegralNuclearInfluenceCutoffEnergy` (all knots with a
  momentum-dependent removal energy, where GENIE throws above it too), within
  1%, with a 10% guard on every knot carrying at least 10% of the peak. A
  plain mean of relative deviations is decided by the threshold knots.
- An official spline from an older GENIE can differ by a known change: before
  commit 18473c80c NC DIS was scaled by the single DIS scale (1.032). Record
  such a factor with its commit and compare after it.
- Scripts: `check4_matrix.py` and `run_check4.sh` (standard matrix against an
  official spline), `local_matrix.py` (against local `gmkspl` runs),
  `jittered_check.py` (check 1), `derivative_sweep.py` (check 3),
  `refresh_channel.py` (rerun one generator of a matrix after a change),
  `status_grid.py` (writes the grids in TUNE_STATUS.md).

Retired as acceptance requirements: node-by-node native replays of integrals,
native finite differences of integrated rates, ppm-level agreement, closure
contracts, installed-wheel replays and signoff reviews. Results already
obtained that way remain valid evidence. No new channel needs them.

## Status notes from earlier work (historical)

These record what earlier campaigns measured. They are not acceptance criteria.

At 1 GeV the opt-in G18 direct-transfer whole rate is qualified for muon neutrinos on carbon-12, argon-40 and iron-56 and for muon antineutrinos on argon-40 and iron-56 at stock XML coordinates, including derivatives with respect to the total normalization and Cabibbo angle. For iron-56 neutrinos the installed rate differs from fine native GENIE by 0.15374 ppm, with 0.04793 ppm native refinement. For argon-40 antineutrinos the installed rate differs from the fine native total by 0.1342 ppm, with native refinement of 0.30094 ppm. For iron-56 antineutrinos the corresponding differences are 0.1522 ppm and 0.08237 ppm. To select both, pass `free_parameters=("CabibboAngle", "QEL-CC-XSecScale")` to `compile_nieves_dispatch` with `direct_transfer=True`. The Cabibbo-angle derivative is per radian. For carbon-12 the installed and fine GENIE rates differ by 0.709 ppm and the native radial and momentum refinement changes the result by 2.656 ppm. [Scoped #6 and #7 route results](../out/h67-installed-route-closeout-v6/review.json)

The stock carbon-12 muon-antineutrino rate at 1 GeV also passes for `AR23_20i_00_000`, `G24_20i_00_000` and `G24_20i_06_22c` through the installed direct-transfer API. The installed rate differs from fine native GENIE by 0.24551 ppm for AR23 and its `G24_20i_00_000` alias and by 0.24644 ppm for `G24_20i_06_22c`. Native refinement changes the respective rates by 1.05331 ppm and 1.04407 ppm. Each tune passed the normalization and Cabibbo-angle operator checks and propagated nonconvergence at a relative tolerance of 10⁻⁸. [Qualification and evidence for the three tune rows](../out/h67-installed-route-closeout-v7/review.json)

For the same correlated carbon-12 antineutrino routes, the public Jacobian, JVP and VJP include `nuclear::SRC-Fraction`. At stock parameters the installed whole-rate slopes differ from fine native finite differences by 0.788 ppm of the slope for AR23 and its G24 alias, and 0.556 ppm for G24_20i_06_22c. [Installed SRC-fraction comparison and statuses](../out/h67-installed-route-closeout-v8/review.json)

The installed momentum-cutoff derivative on these correlated carbon routes also passes. At the stock cutoff of 0.7 GeV the positive-removal law accepts momenta up to 0.30319 GeV on the tested radial rules. Varying the cutoff near stock changes the relative tail normalization. Finite differences recomputed the native-bin probabilities at every radius. The installed slope exceeds the fine native slope by 0.997 ppm for AR23 and its G24 alias and 1.041 ppm for G24_20i_06_22c. Native radial refinement changed the slopes by 0.0214 and 0.0273 ppm of the nominal rate per GeV. The public transfer rule requires the displaced cutoff to stay above the accepted bins. [Native finite differences](../out/h67-correlated-carbon-cutoff-whole-v1/review.json) · [Installed Jacobian, JVP and VJP](../out/h67-installed-route-closeout-v9/review.json)

**2026-11-15 correction and campaign:** [Heading 5 is reopened](dev/PORT_HEADING_STATUS.md) after a native LocalFGM empty-histogram sampler counterexample. **7/22 original headings remain accepted.** Its sealed nonempty-histogram results remain valid in their documented domains. Full headings 6, 7 and 8 are in progress; heading 3 remains deferred for a real EvtLib asset. No new whole-tune qualification is claimed.

The in-progress [general NewQEL interface](dev/NUCLEAR_GENERAL_QEL_PORT.md) distinguishes the conditional-success state law from explicit finite spectral histories. The newly identified SF2D retry exhaustion and unprovided-target zero reset are implemented and under qualification. It also preserves the accepted LocalFGM empty-histogram atom. The Pauli-CDF reduction, optional EffectiveSF component quadrature and resumable public operator execution remain under qualification. Complete source measures, support checks and separate value/derivative gates are retained.

**2026-11-02 GVLE flavor update:** [Four bounded free-H total profiles](dev/TUNE_GVLE_FLAVORS_PORT.md) are accepted at 5, 20 and 80 MeV (+12, -12, +14, +16). The -14/-16 Default lists contain an IBD channel rejected by their selected native model; those inclusive totals remain unsupported. Full tune qualification remains open.

**2026-11-01 reviewed campaign update:** [Six bounded component profiles](dev/REVIEWED_CAMPAIGNS_2026_11_01.md) have passed saved-evidence review. Complete tune qualification remains open; the C12 36-control regression and its gates are unchanged. The resumed tranche uses at most two Sol/Luna subagents.

The [active execution report](dev/INCLUSIVE_PORT_EXECUTION.md) records shared contracts,
isolated native-oracle pilots and incremental family evidence. Each family's
domain/receipts govern its qualification; none implies all-tune closure.
The [common adapter contract](dev/COMPILED_MODELS.md) adds per-component value and
derivative refinement checks. Shared-parameter VJP checks occur before consumer
summation; missing components and incompatible input-bin coordinates fail.
[Independent review](../audit/full-port-execution-2026-10-31/review-compiled-models/REVIEW.md)
and [integration evidence](../audit/full-port-execution-2026-10-31/compiled-models/integration.json)
cover the initial adapters without expanding the family qualification domains.

The [full inclusive-port plan](dev/FULL_GENIE_PORT_PLAN.md) applies this contract
per model/configuration/probe/target/observable and distinguishes forward,
gradient, nuclear/projection, native-total and tune-composition qualification.
New families need declared domains and accuracy budgets before promotion.
Existing C12 data-scaled thresholds remain unchanged; they are not universal
tolerances for unrelated observables. Planning/inventory work is not validation.

This document defines physics acceptance work. Completed evidence includes the
runtime audit, analytic moving-boundary prototype, [C12 QE](dev/QE_C12.md),
[C12 MEC and QE regression](dev/MEC_C12.md), [elementary RES/DIS](dev/RES_DIS.md), and
[nuclear RES/DIS plus complete C12 point spectra](dev/NUCLEAR_RES_DIS.md).
QE/MEC each have 280 native points and three finite bins;
RES/DIS have 468 native points, 33 control checks at two finite-difference steps,
physical Wcut integration checks, and numerical derivative checks for all 76
explicit inputs. The full native PDF-floor derivative is undefined at .8;
validation separates nominal values/selected fits from smooth full-input tests.
The three RES width-limit derivative checks use an independently converged
integral of the native BW formula because the cached native quadrature is noisy.
The nuclear continuation adds 576 bound-state comparisons, 42 native measure
checks, eight kinematics in both DIS join modes, and derivative/refinement
checks across 97 explicit inputs. Independent Wcut surface and spline-bulk
checks use native scanner states. Four smooth folded controls are also checked
against scanner finite differences in both modes. The complete C12 interface
has 100 explicit inputs and separate component statuses; its initial-fit
Jacobian uses the eight requested controls. Experimental bins, full target/model
coverage, microscopic tensor/PDF parameters and the student's fit remain open.

The scanner default and direct AGKY DIS paths are distinct off-shell contracts;
acceptance uses matching modes. Nuclear point comparisons have a stated pilot
budget of 0.5% relative plus 0.0002 nb/(GeV unit cosine), with scanner and JAX
refinement reported separately. This budget is not a fit-level uncertainty.
Tensor knots have valid values but may have nonsmooth shape derivatives. The
combined total accepts those values, rejects invalid/nonconverged components,
and requires defined/converged derivatives for a fit Jacobian. Selected scale
parameters may be differentiated at fixed tensor knots.

## Reference hierarchy

1. Analytic identities and independent limiting-case calculations.
2. Direct kernels from the explicitly resolved GENIE source/build/configuration.
3. Scanner component predictions under matching folds, units and normalization.
4. Experimental observables constructed according to dataset definitions.

Native events may provide separate checks but are not the default numerical
oracle. Known empirical-MEC finite-retry bias in historical G18 samples does
not define G21 tensor physics or justify copying that bias.

## Configuration and provenance

Every comparison records, in its summary file: tune identifier; GENIE and
scanner commits; parameter vector and overrides; target, probe and kinematics;
units; cuts; quadrature controls; command; component and status results.
Executable, library, XML and data hashes are required only for comparisons
that are published or shared outside the project. Reference adapter code is
versioned in this repository.

## Values and physics invariants

- Test each component and hit species before totals. Never accept cancellation
  between two incorrect components as total agreement.
- Verify tensor-grid entries, off-grid interpolation, edge/support conventions,
  lepton contraction, dimensional factors and nuclear/species scaling.
- Verify resonance sum, line-shape normalization, DIS flavor bookkeeping,
  multiplicity-probability normalization and DIS/NRB scale coupling.
- Test nominal and multiple perturbed parameter vectors, several kinematic
  regimes and at least the targets claimed by the first release.
- Include physical zeros, nonphysical inputs, missing assets, unsupported
  models and exhausted quadrature budgets; their statuses must be distinct.
- Verify original physical cuts without fitted normalizations or arbitrary
  boundary smoothing. A total fails if any required component fails.

The scanner's raw d2 in Eprime/costheta is per GeV per unit cosine. For
azimuthally symmetric per-steradian output divide by 2*pi; nb to microbarn
requires another division by 1000. Distinguish per nucleus from per nucleon.
Record units explicitly rather than inferring them from filenames.

## Derivative tests

1. Analytic scale derivatives and mixed DIS/NRB dependence provide simple controls.
2. For a normalized random direction v in scaled parameter coordinates, compare
   autodiff J*v with centered finite differences over a sequence of step sizes.
   Tighten reference integration enough to identify a stability region. Near
   constraints, use suitable one-sided checks; label actual nondifferentiability.
3. Test parameter-dependent normalization and invariances/cancellations, including
   target/reference energy-shift cancellations and genuinely inactive parameters.
4. Refine integration independently for values and gradients. Forward convergence
   alone is not derivative convergence.
5. For moving boundaries, include analytic integrals with known endpoint terms,
   root motion, Wcut crossings and threshold/topology changes. A derivative of
   a discretized step function is not proof of the physical integral derivative.
6. Finite differences of the JAX forward pass alone can share a modeling error.
   The independent route is check 1 at jittered parameter vectors: if the
   ported kernel matches native GENIE pointwise at nominal and at perturbed
   parameters, its parameter dependence is right, and autodiff differentiates
   that code exactly. Native finite differences of integrated rates are not
   required.
7. Check shared parameters across all dependent components and optional branches.
   Unsupported parameters must fail explicitly rather than return zero.

## Accuracy budgets

The defaults are in the tune-first contract at the top of this document. They
are set by what a fit can see: model and data uncertainties are at the percent
level or above, and GENIE's own integrals carry 1e-3 to 1e-4 tolerance.
Agreement tighter than that is not a goal. Use combined absolute/relative
tolerances, since relative error alone is meaningless at zeros. Report
pointwise worst cases, not only a mean. For a data comparison, assess the
aggregate discrepancy using the data covariance where available, e.g.
delta_mu^T C^-1 delta_mu, and test whether numerical changes shift fitted
parameters or the objective materially.

Numerical quadrature error, reference approximation error, response-table
discretization and physical model uncertainty are different quantities. Embedded
quadrature estimates are diagnostics, not rigorous bounds or model uncertainty.

## Experimental and fit checks

Use the published data definition. A central-angle point curve is not an
energy-bin/solid-angle average. Integrate in cos(theta) with the proper
acceptance and normalization; split integrations at cuts such as the active
Q2 floor. Respect whether data are radiatively corrected and whether acceptance
has already been unfolded. Do not add a second experimental correction.

Record covariance availability and correlated normalization nuisances. Do not
infer priors from the screenshot's percentages. For the student comparison,
reproduce the existing objective and bounds before changing fitting methodology.

Run synthetic-data closure for identifiable parameter combinations, multiple
starting points, held-out kinematics and a tighter-integration refit. Report
Jacobian singular values/degeneracies and distinguish local Hessian uncertainty
from a profile or posterior result. Include an exposed parameter outside the
original eight in an integration-level test before claiming generality.

## Performance and resumability

Report compilation, steady-state prediction, derivative and full-fit timings
separately, with hardware, precision and accuracy settings. Synchronize backend
work when timing. No speed claim before equivalent-accuracy measurement.
Costly reference grids/fits must emit periodic stdout progress and save
parameter vectors, objective, optimizer state where available, completed chunks
and immutable input/runtime identities. Resume matching checkpoints; preserve
failed partial outputs rather than starting over by default.

## Prepared fit checks

The prepared specialization adds kernel/basis value and full RES-parameter gradient checks, direct-versus-prefix spline value/derivative checks, polynomial-clamp rejection, spline endpoint/zero-measure checks and support-domain rejection. Its fit gates each component and scaled derivative against independently refined quadrature in units of released random errors. This does not weaken the general observable acceptance tests. See [FAST_C12_FIT.md](dev/FAST_C12_FIT.md).

The XML/generic-fit milestone adds tests for consumer-qualified provenance,
native layer consistency, duplicate declarations, vectors/matrices and direct
table leaves; canonical coordinate collisions, rejected phase-two/inactive/
discrete/unsupported controls; fixed-input cache identities and checkpoint
integrity; live multiplicity/removal-energy derivatives; and general BY and
width-limit derivatives against finite differences. Native extraction receipts
cover G21/EM, G18/CCQE, G18/Default and overlay precedence. These configuration
checks do not establish physics or gradient coverage for arbitrary tunes.
The full regression suite passed 95 tests; subsequent fast-domain/shape guards
passed the eight affected focused checks. See [the snapshot](../audit/xml-parameters-2026-10-30/README.md).

## Shared-fit plot diagnostics

Every comparison panel reports chi-square and labelled degrees of freedom. Under diagonal errors with no priors/active constraints, the current local-linear diagnostic uses `N_g - trace((J J^+)_gg)` so panel dof sum to `N - rank(J)`. Tests cover shared and degenerate controls, group-specific directions, basis changes, fixed/saturated models and invalid inputs. This diagnostic does not establish convergence.

The [expanded XML descent](dev/XML_DESCENT.md) checks every selected derivative at
three initial vectors, every five accepted steps and the endpoint. Both matched
250-step runs pass refinement and whole-loss finite differences. At active
bounds, finite differences use an inward second-order stencil; projected
descent is tested against a constrained quadratic. The plots remove active
columns for a conditional fixed-active-set dof approximation, retaining the
unconstrained diagnostic too. This is not exact constrained-fit dof or a p-value.

The [moving-Wcut continuation](dev/MOVING_WCUT_FIT.md) adds local Gaussian primitive
and boundary tests, spline knot-union integration, low-cut cancellation checks,
two-level refinement of all eleven derivatives across nine cuts, constrained
L-BFGS and explicit native cached-join branch handling. Its 28 focused checks
pass. Three-point native comparisons at three cuts pass separately for RES/DIS.
An additional benchmark-scope test checks rejection of unprepared free controls
and unhandled priors; the guarded driver revalidates the unchanged endpoint.
The final endpoint itself fails native comparison through KNO overflow; this is
retained as a failure, with a one-coefficient control comparison, not counted
as a passing tune validation. At a coupled physical constraint, dof use the
Jacobian in its tangent space rather than simply dropping individual columns.

The [GENIE-compatible fit](dev/GENIE_COMPATIBLE_FIT.md) adds regression against the
previous native-breaking endpoint, coupled projection/tangent checks, negative
beta and full-W coverage, arithmetic failures beyond positive mean, and a true
MEC-knot one-sided derivative test. Its 34 focused tests pass. Native oracle
qualification covers seven admitted cases and the reproduced rejected case;
four actual fit checkpoints pass dense-W/cache/threshold checks. The boundary
checkpoint and endpoint pass independent scanner component comparisons.
The earlier MEC central-FD failure is preserved, with the same checkpoint
resumed using explicit interpolation regions. No native library is modified.

The [all-supported-XML run](dev/ALL_XML_FIT.md) checks all 36 scaled derivatives and
component values over 250 points at steps 0, 5 and 10. The initial order-12 RES
check failed and is retained; orders 20/28 pass. Final refinement maxima are
0.000433/0.000199 random-error units for values/derivatives. All-column feasible
finite differences at three points pass initially/finally (max 8.36e-10 error
units). Threaded and serial values/Jacobians agree exactly at three points.
Three dense native KNO checkpoints include all four fitted multiplicity weights;
all pass. Endpoint scanner RES/DIS agree within 0.005790%/0.002439% at three
points. A nonnominal R0 test verifies the direct CommonParam/NUCL override.
Fifteen final focused tests pass; the audit retains the earlier full-suite test-
fixture failure and its corrected rerun. No GENIE/scanner source is changed.

The [optimized live run](dev/ALL_XML_OPTIMIZATION.md) passes all 119 tests. Initial
and endpoint feasible finite differences cover every one of the 36 columns at
three points (maximum 2.31e-7 random-error units). Full-data refinement at steps
0/5/10 has maximum value/gradient differences 0.000600/0.001957 (limit 0.02).
Full-data old/new comparison at both original parameter vectors has maxima
0.000378/0.002014. The native 300-knot interpolation itself is unchanged.
KNO checks pass at steps 0/5/10, 1,652 native evaluations each. Endpoint scanner
differences are at most 0.005790% RES and 0.003136% DIS at the three check points.
Timing receipts identify 250 fresh computed points per accepted gradient;
cached replay is excluded from the reported physics timing. Actual PDF renders
of all three comparison figures were inspected, including per-panel chi2/dof.

The [local structural continuation](dev/LOCAL_STRUCTURAL_OPTIMIZATION.md) passes
175 tests. All 36 finite-difference columns and three feasible directions pass
at three points initially and at both ten-step endpoints. Maximum finite-
difference/directional errors are 2.31e-7/9.26e-10 random-error units. Full 250-
point component and all-column refinement passes at steps 0/5/10, including a new
loss-gradient relative-error gate. Worst value/column differences across the
prepared runs are 0.001307/0.006544 (limit 0.02). At both exact old vectors,
old/new values/columns agree within 0.000589/0.000196 error units. Six native
KNO checkpoints (1,652 evaluations each) pass; independent scanner RES/DIS
endpoint differences stay below 0.005773%/0.011975%. Seven PDF renders were
inspected with chi2/dof displayed. Current-vector RES qualification, explicit
fallback/nonfinite behavior and interrupted-cache receipts have regressions.
The failed initial adaptive DIS ladder is retained; the corrected ladder is
independently qualified and optional. The slower x-ordered DIS prototype is
not used for the reported fits. All 36 controls and native constraints remain
intact; GENIE/scanner sources are unchanged.


The [direct/optimizer continuation](dev/DIRECT_OPTIMIZER_ROUND2.md) passes 226 tests.
The first profiled fit is explicitly unpromoted: an independent stronger DIS
reference found a 0.0216847-sigma PDF-floor derivative discrepancy, exceeding
0.02 although the original paired refinement passed. Its replacement uses
join strides 4/2 and retains the original gates. Full-data refinement passes
at 0/5/10; three sensitive stronger-rule DIS checks have maximum derivative
error 0.0162204 sigma, with the two strong references agreeing within 1.08e-10.
Raw all-36 FD/directions and full-data profiled residual directions pass;
maximum FD/profile-direction errors are 4.49e-7/2.35e-7 sigma. Recombined full
Jacobians agree with direct evaluation within 1.92e-14 sigma. All 4,956 native
KNO evaluations and six RES/DIS endpoint comparisons pass for the replacement;
maximum endpoint discrepancies are 0.00853%/0.00773%. The audit keeps the failed
strong check, original trial and corrected test fixtures. Five final PDF
renders retain chi2/dof and were inspected. Source and native runtime identities
remain locked; no GENIE/scanner changes are made.

The [longer Gauss–Newton fit](dev/LONG_GAUSS_NEWTON.md) retains the unchanged
0.02-random-error-unit value/column and 5% whole-gradient gates. Original-rule
step-15 refinement fails at 5.306%; stronger stages are requalified at their
actual starting vectors. The final all-250-point stronger reference passes with
maximum value/column differences 4.62e-5/0.001794 and whole-gradient relative
error 0.2234%. Its chi2 differs from the fit by only 0.000360. Three sensitive
DIS checks show strong/highest derivative agreement within 0.000295 units.
All 36 inward-feasible endpoint FD columns and three raw directions pass
(maxima 1.20e-9/1.70e-9 units). Three full-data profiled directions pass within
1.24e-6; full-model Jacobian recombination agrees within 1.07e-14.

An intermediate higher-Wcut native KNO failure is not dismissed after a passing
retry. Source inspection and independent cap calculations identify an
uninitialized AGKY `fForceNeuGenLimit`: 125 discrepant rows match cap 10, while
identical replay inputs match cap 18. That continuation is unpromoted. The new
Wcut <= Mn+10*m_pi-1e-8 restriction excludes the observed inclusive suppression
ambiguity, leaving GENIE unchanged. The fresh accepted continuation passes five
native KNO checkpoints (8,260 points, max 8.89e-16 absolute difference), and
cap-10/18 calculations agree exactly on 8,310 sampled points. Separate scanner
endpoint RES/DIS differences at three points are at most 0.00659%/0.00322%.
These are inclusive/sampled claims, not a repair of native undefined behavior.

Fifty focused continuation/constraint/direction tests pass. Four final PDF
renders were inspected, retaining per-panel chi2/dof and the local-linear,
active-constraint qualification. The final chi2=528.8371 is budget-limited and
still improving; no convergence or statistical goodness-of-fit claim is made.

The [third performance pass](dev/PERFORMANCE_ROUND3.md) passes all 241 tests.
At identical late-fit quadrature, all-250 component values/36 scaled-coordinate
columns match the preserved implementation within 8.26e-15/1.89e-14 error units;
whole-gradient relative error is 1.36e-13. Matched ten-step histories agree
within 2.22e-13 in chi2, with identical trial decisions and unchanged native
constraints. Fresh evaluations improve from 6.753 to 5.611 s at three workers,
or 5.054 s at six. Recorded descent work improves from 72.636 to 52.007 s.

The independent stronger full-data endpoint rule passes at 4.65e-5/5.99e-4
value/column error units and 0.2457% whole-gradient difference. All 36 feasible
FD columns pass initially/finally at three points (maximum 1.20e-9 units),
three raw directions pass within 2.02e-9, and three full-data profiled directions
within 5.88e-6. Full-Jacobian profile recombination agrees within 7.13e-15 units.
Native KNO passes 4,956 evaluations at 0/5/10; cap-10/18 predictions agree on
4,986 samples. Separate scanner endpoint RES/DIS differences are at most
0.00521%/0.00318%. The original accuracy gates and Wcut restriction are intact.
Two final comparison PDF renders were inspected with chi2/dof boxes.

## Fused x-outer DIS qualification (2026-10-31)

The selected six-x-node, one-log-momentum-node discrete-AD rule passes full-250
initial, step-5 and final refinement under the original 0.02 component/column
and 5% whole-gradient gates. Stronger independent p-outer DIS gives a final
maximum column difference of 0.00800 random-error units and whole-gradient
relative difference of 0.404%; chi2 changes by 0.000377. All 36 feasible self-FD
columns at both endpoints pass at three points (maximum 0.000478 units), using
the unchanged 0.002 gate. The implementation also has staged-path/all-column
parity, physical-zero pruning, logarithmic-coordinate and nonzero Wcut-flux tests.

The cheaper continuous-gradient experiment is separately identified: its fine
physical-gradient comparison passes, but four coarse self-FD columns fail.
Those failures are retained and prevent selection; production uses full discrete
AD. [PERFORMANCE_ROUND4.md](dev/PERFORMANCE_ROUND4.md) and its audit contain numerical
settings, matched timing/fit receipts, raw/profile directions and native checks.
No baseline check or GENIE constraint is relaxed.

Three raw directions pass within 4.16e-9 error units and three full-data profiled
residual directions within 1.01e-5; full-Jacobian recombination is within
1.07e-14. Native KNO passes all 4,956 evaluations at steps 0/5/10, with a maximum
7.78e-16 difference. Both observed native cap prescriptions agree on 4,986
samples; sampled scanner endpoint RES/DIS differences are at most
0.00539%/0.00312%. Nominal plot values agree with the saved direct baseline within
1.97e-5 error units. Five PDF renders were inspected, including the shared-
parameter and conditional-constraint interpretation of the chi2/dof boxes.

## Direct x-coordinate contraction (2026-10-31)

At identical quadrature, the full-250/all-36 benchmark agrees with the preserved
implementation within 1.62e-14 value and 2.21e-14 derivative error units, with
5.43e-14 whole-gradient relative change. Matched ten-step histories differ by
at most 3.34e-13 in chi2 and 4.22e-14 in scaled coordinates; all 11 nonlinear
trial decisions match. The endpoint-sharing alternative is tested but remains
off by default because it offers no measured gain.

Stronger independent p-outer endpoint quadrature passes within 4.97e-5 value/
0.008252 derivative units and 0.371% whole-gradient difference. All 36 self-FD
columns at both endpoints pass the original 0.002 gate (maximum 0.000482 units),
three raw directions pass within 2.19e-9, and three full-data profiled directions
within 1.11e-5. Full-Jacobian recombination is within 9.81e-15. Native KNO passes
4,956 samples; both observed native cap prescriptions agree on 4,986 samples.
Three scanner endpoint RES/DIS differences are at most 0.00960%/0.00307%.
No gate or native compatibility constraint changes. See
[PERFORMANCE_ROUND5.md](dev/PERFORMANCE_ROUND5.md) and its audit for the receipts.

All 253 tests pass. Five PDF renders were inspected, retaining conditional local
chi2/dof diagnostics. Nominal plot values agree with the same-rule baseline
within 7.13e-15 error units; timed active-node counts are identical.

General QPM/BY structure functions and direct QPM/Aivazis densities are
independently reviewed; see [DIS densities](dev/GENERAL_DIS_CROSS_SECTIONS.md).
All represented XML controls, PDF aliases, off-shell masses and standalone
execution have bounded evidence. [Two CC finite bins](dev/GENERAL_DIS_INTEGRALS.md)
also pass native-node, derivative and refinement checks. Broader full-support profiles, nuclear folds and tune closure remain active work. The original
C12 implementation and its 36 controls are unchanged.

The latest bounded additions include [live nuclear histogram quadrature](dev/NUCLEAR_HISTOGRAM_QUADRATURE.md),
[empirical MEC shape](dev/EMPIRICAL_MEC_PORT.md), and MK angular/massless-current
profiles in the [weak resonance report](dev/WEAK_RES_PORT.md). Fixed-radius nuclear
folds, empirical rate closure, MK full integrals and general DIS/AGKY/KNO
qualification are active. Native DIS total-integrator failures remain separate
from the pure integral's refinement. No full tune is qualified.

The latest bounded qualifications add the [full-support CC DIS profile](dev/GENERAL_DIS_FULL_INTEGRALS.md),
[empirical weak MEC reweighting](dev/EMPIRICAL_MEC_REWEIGHT_PORT.md), MK outgoing-lepton
point projection, and [separately checked CEvNS integrals](dev/CEVNS_INTEGRALS_PORT.md).
Native adaptive DIS totals, other profiles, nuclear folds and full-tune closure
retain their separate open status.

The [general DIS outgoing-lepton point projection](dev/GENERAL_DIS_PROJECTION.md)
now has120 native points, complete represented XML evidence and isolated execution.
[Normal empirical NC MEC](dev/EMPIRICAL_MEC_NC_PORT.md) is qualified with its
selected nuclear Ahrens/QELXSec child and all10 XML controls. Empirical reweight
panel repairs preserve accepted nominal values; the reproduced near-root numerical
derivative case remains explicitly unqualified. The [DIS integration report](dev/GENERAL_DIS_FULL_INTEGRALS.md)
records an exact-duplicate-cut derivative repair and its old-native-evidence bridge;
full NC/EM acceptance remains pending. No full tune is qualified.

The [portable LHAPDF grid profile](dev/LHAGRID_PORT.md) now has37,240 native values,
four regular-coordinate derivative stencils, eight focused tests and four isolated
eager/JIT/JVP/VJP cases. It covers the exact external cteq6 member0 single-Q-subgrid
logcubic/ForcePositive1 profile in-grid. HEDIS and full high-energy tune closure
remain separate work.

[General AGKY and KNO](dev/GENERAL_AGKY_KNO.md) now have a sealed bounded package:
all37 AGKY,66 uncached-KNO and39 cached-factor XML controls, finite-W histogram
integrals, source/status bridges and38 isolated cases. The seal verifies733 native
configurations and679,298 rows. Cached cross-section integrals and full tune
composition remain open.

[Full-support DIS NC and EM profiles](dev/GENERAL_DIS_FULL_INTEGRALS.md) now pass
all27 XML coordinates at two derivative steps, independent refinement and isolated
execution. Each seal verifies112 native receipts and runtime/configuration identity;
large scientific caches remain local with versioned payload hashes. The exact
E10 C12/proton, SF/PDF-floor0.91/0.86 profiles do not qualify default-floor tunes,
native adaptive Integral results or nuclear folds.

[Bardin radiative inverse muon decay](dev/BARDIN_IMD_PORT.md) now has sealed
converged and native-QK31 integral profiles: six fixtures and 36 kinematic finite
differences per profile, plus 18 isolated cases. The native-QK31 density matches
1,296 native points. The broad converged-profile boundary discrepancy and the
limited scalar native-adaptive comparison remain explicit; complete tune closure
is still open.

The latest bounded nuclear QE, stationary nuclear RES, MK-bin and diffraction
seals are indexed in [the execution report](dev/INCLUSIVE_PORT_EXECUTION.md). They add distinct value/derivative/operator evidence;
state averages and complete-tune qualification remain separate gates.

[The narrow cached-KNO integral](dev/GENERAL_AGKY_KNO.md) now has its own all66-XML seal, native
value/derivative refinement and isolated execution checks. Broader bins, full
totals and tune/nuclear composition remain separate work.

[HEDIS LO density](dev/HEDIS_PORT.md) now has a bounded all17-XML continuous-profile seal,
six discrete value profiles and four isolated operator cases. The ledger also
indexes stationary nuclear RS/BRS integrals and separate muon/tau diffraction
totals. HEDIS integrals/NLO and complete-tune closure remain open.

[Flux and target-number mixtures](dev/FLUX_MIXTURE_OBSERVABLES.md) now have a reusable observable interface with live normalization, explicit units, unweighted required-child checks and a bounded H/C NuElectron native/analytic derivative certificate. CompiledSum mixtures, moving energy thresholds and complete tune qualification remain open.

[Ordinary dark-DIS finite bins](dev/DARK_DIS_INTEGRALS_PORT.md) now have two independently reviewed stationary C12 selected-hit profiles: all28XML coordinates,112two-step checks,12/20rule refinement and isolated operators pass. Full totals, nuclear motion and complete tune qualification remain open.

[Full-support coherent-photon projection](dev/PHOTON_COHERENT_INTEGRALS.md) is independently accepted for C12,+14 at100TeV: value/log-energy derivative refinement,516096native density rows,two derivative steps and isolated operators pass. This qualifies the deterministic full-support density projection; owning native Integral and full tunes remain separate.

The [general named SuSAv2 QE compiled adapter](dev/COMPILED_SUSAV2_QE.md) is independently accepted for the saved C12/Ar40 point/bin profiles. Ten isolated operator profiles, three direct-value checks and38sealed native derivative comparisons pass with no native resampling. Numerical availability remains separate from native qualification; Default, general geometry and owning totals remain unqualified.

[Explicit component-sum flux observables](dev/COMPONENT_FLUX_MIXTURES.md) now preserve every required channel before weights and sums. The bounded GVLE Default anti-nue H1 native-total flux profile passes all7XML and4experimental derivatives,29native configurations and5guarded operator modes; normalized single-target abundance cancels exactly. Moving energy thresholds and complete tune qualification remain open.

The [baseline SuSAv2 MEC compiled adapter](dev/COMPILED_MEC.md) is independently accepted for five saved point/bin profiles, with 20 tests and 54 two-step native derivative comparisons. No native science was repeated. Weak profiles require the explicit diagnostic tensor; the original weak asset, optional W maps, owning totals and full tunes remain unqualified.

The opt-in [checked component sum](dev/CHECKED_COMPONENT_SUMS.md) preserves actual child value and gradient statuses, including failures that a finite raw kernel could conceal. Twenty-five tests and the saved 59-energy GVLE H1 recipe pass; public values and operators remain bitwise identical on the valid recipe. This adds no physics or tune qualification. Legacy composition remains unchanged.

The [full-support single-kaon reaction sum](dev/STRANGE_KAON_REACTION_INTEGRALS.md) is independently accepted at C12, positive muon neutrino and E=2 GeV: NN, NP and PP are complete and disjoint for this selected process list. The sum is 1.209859172262931e-12 GeV^-2 per nucleus; all six XML derivatives, all-axis refinement and saved additive direct/JIT/Jacobian/JVP/VJP evidence pass. Actual child statuses/errors are preserved. This adds 98 native configurations to the unchanged accepted NN evidence; owning stochastic Integral, wider profiles and full tunes remain unqualified.

The [named SuSAv2 QE default-domain projection](dev/SUSAV2_DEFAULT_DOMAIN.md) is independently accepted for Ar40 electrons at E=1 GeV: required proton/neutron contributions sum to 0.2732278122998032 GeV^-2 per nucleus. All 28 two-step native species-coordinate checks, ten isolated modes and independent full-domain measure reconstruction pass. The seventh XML coordinate, NSV-Q3Max=2 GeV, is locally inactive. Original tensors, source scaling and cut semantics are preserved; algorithm Default construction, stochastic owning Integral and full tunes remain separate.

The [complete matched nuclear QE radial value](dev/NUCLEAR_QEL_RADIAL_PORT.md) is independently accepted for the explicit C12 muon-neutrino E=0.8 GeV fixture: all 1,564 radial nodes pass, with native/pure relative difference 1.45e-10. Separate full p64 and r8 pure refinements change the result by 2.95e-8 and 6.00e-10. Remaining angular-axis refinement, nuclear XML/FF gradients, owning Integral and full tunes are not promoted.

The [SuSAv2 MEC EM default-domain projection](dev/SUSAV2_MEC_DEFAULT_DOMAIN.md) is independently accepted for Ar40 electrons at E=1 GeV: one inclusive response gives 0.043042090915534056 GeV^-2 per nucleus. All 14 native two-step XML checks, five isolated modes, independent guard-area and 64,897,458-row arithmetic checks pass. The original EM asset and native target scaling are preserved without pair duplication. Optional profiles, original weak-reader failure, stochastic owning Integral and full tunes remain separate.

The [bounded nuclear QE R0 derivative](dev/NUCLEAR_QEL_R0_BOUNDARY.md) now passes for the separate active-cutoff R0=.7 fm C12 fixture. Full live-rule AD agrees with an independently reconstructed native boundary reference to 1.94e-7 relative. This uses the source-derived normalized-boundary identity, with the native radial expectation and exact endpoint; nominal R0=1.4 relative tail accuracy, generic nuclear gradients, joint five-axis convergence and full tunes remain unqualified.

The [complete-support coherent AR total](dev/COHERENT_AR_FULL_TOTAL_ACCEPTANCE.md) is independently accepted at C12, +14 NC, E=1 GeV: all 4,032 outgoing nodes, three value/energy-derivative refinements, two complete native energy stencils and 30 isolated panel operators pass. The native total is 1.002230793773668e-12 GeV^-2 per nucleus. This selected scalar-energy certificate has zero active owning physics XML controls; general constant-tree derivatives, native COHXSecAR Integral and full tunes remain unqualified.

The [compiled full-domain QE/MEC subset](dev/COMPILED_TENSOR_TOTALS.md) is independently accepted for Ar40 electron EM at 1 GeV: three required rows, eight shared/owning XML coordinates, 20 actual isolated operators and 42 focused tests. Raw gradient qualification is retained; this subset does not qualify a complete tune or the stochastic owning Integral.

The [complete nuclear QE angular value refinement](dev/NUCLEAR_QEL_RADIAL_ANGULAR.md) is independently accepted over all1564 radii at fixed r4/p32. The orientation/transfer/azimuth rule doubles to32/64/48; the complete value changes by 1.16e-12 relative. Joint finest-rule convergence and integrated gradient/tune qualification remain separate.

The [bounded nuclear-control pilots](dev/NUCLEAR_QEL_BOUNDED_CONTROLS.md) are complete: two full radial measure rules and five conditional derivative cases. The coarse r4 normalization derivative misses its gate, while r8 passes; complete folded nuclear gradients and moving-interface terms remain unqualified. Measured warm cost is 19.55 seconds per conditional radius.

The [nominal R0 continuous-boundary reference](dev/NUCLEAR_QEL_R0_NOMINAL_REFERENCE.md) is independently accepted at 1.85e-7 relative to the native-derived composition. The literal finite-rule r4/r8 AD limitations remain, both one-ulp geometry conventions are explicit, and no production derivative or full-tune qualification changed.

The [dark-DIS owning-state value pilot](dev/DARK_DIS_OWNING_VALUE_PILOT.md) matches native and pure kernels over 13416 full-support nodes for one selected C12 u-valence row. Order2 to 4 changes the total by 0.2338%, so convergence, the 16-row sum, gradients and full tunes remain open.

The [nuclear QE derivative campaigns](dev/NUCLEAR_QEL_FF_ANCHOR.md) now include complete 42-coordinate momentum (B), angular (D) and radial (C64) refinements for the retained C12 fixture. All three individual gates pass. The [SRC/cutoff anchor](dev/NUCLEAR_QEL_BOUNDED_CONTROLS.md) is complete at its base rule. Joint finest-rule convergence, generic nuclear-control refinements, native fullfold derivatives and full tunes remain open. The [four-campaign checkpoint](../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/REPORT.md) is complete. The subsequent [single p64 removal diagnostic](../audit/continuous-campaign-2026-11-02/radial-M1-qphi-p64-execution-review/REPORT.md) also completed: the scaled momentum derivative gap remains 7.55986e-6 against a 1e-7 gate after q/phi refinement. The subsequent [response attribution](../audit/continuous-campaign-2026-11-02/radial-removal-attribution-review/REPORT.md) completed in 135.6 active seconds and localized the gap to explicit removal response below the fixed q0/Pauli join; the larger upper node/weight changes cancel. The subsequent [support-aligned tranche](../audit/continuous-campaign-2026-11-09/removal-support-tranche/REPORT.md) identifies that feature and passes all 24 cases: dense/nearby momentum refinement and dense two-step removal/radius finite differences. The dense scaled removal gap falls to 1.97e-12. The opt-in split preserves default behavior; full radial/native derivative and tune qualification remain open.

The [bounded nuclear forward-AD pilot](dev/NUCLEAR_QEL_BOUNDED_CONTROLS.md#forward-differentiation-cost-pilot) matches the saved five-column reverse derivatives at two radii, with measured cost and raw markers retained. Three additional join-region bridges and full folded gradient/refinement work remain separate.

The [selected dark-DIS value refinement](dev/DARK_DIS_VALUE_REFINEMENT.md) now passes both empirical axis gates at q12/x12. The explicitly overlaid profile remains separate from native default XML aliases; gradients, the full channel sum and owning Integral/tune qualification remain open.

The subsequent [momentum measure diagnosis](../audit/continuous-campaign-2026-11-02/radial-momentum-source-review/REPORT.md)
passes p32/p64 piecewise moments and removal tangents through degree 63 in
1.4053 seconds, with zero cross-section calls. The original response derivative
gap remained unresolved at that checkpoint; the two-order response/transport
decomposition has since completed as described above. No nuclear-gradient or
tune qualification changes.

The [compiled free CCQE adapter](dev/COMPILED_FREE_CCQE.md) now exposes the full COM density, transformed Q² density and explicit support-split total with all 42 XML coordinates and selected/full Jacobian/JVP/VJP. Ten focused tests, 14 existing-adapter regressions and three guarded standalone profiles pass. Saved native evidence is reused with checked source/cache identities; no native calculation was repeated. The unsplit native owning Integral, nuclear folds and complete tunes remain separate obligations.

The [selected dark-DIS Cut21 follow-up](../audit/continuous-campaign-2026-11-09/parallel-tranche/dark-cut21/REPORT.md) closes the fixed-profile PDF/clipping regularity proof and independent x refinement, with two native finite-difference steps across 386,880 owning-density rows. This qualifies the selected continuous-density derivative at the explicit overlay28 point. Raw finite-rule gradient status remains 7; the old coincident-cut finite rule, full28 operator, default26 map, full16-row sum and native adaptive total are not promoted.

The [30-case prejoin-radius continuation](../audit/continuous-campaign-2026-11-09/parallel-tranche/prejoin/REPORT.md) adds an opt-in `q0-forward` momentum split on the q₀-controlled side of the join. All 31 momentum-refinement, two-step radius-FD and retained-value gates pass at the failing radius and two nearby anchors, including the zero-join postjoin case. The center scaled radius gap falls from 7.46e-6 to 1.12e-10 against the unchanged 1e-7 gate. Default and earlier `pauli-forward` paths remain bit-identical on the regression matrix. This closes the bounded prejoin case; general branch coverage, full radial/native derivative qualification and complete tunes remain open.

### Outgoing CCQE and two family adapters

The [free CCQE outgoing extension](dev/FREE_CCQE_OUTGOING.md) supplies the energy
spectrum and finite energy/angle integrals, including both massive-tau branches.
Eighteen native finite-bin values and 336 two-step XML derivative comparisons
pass in the declared profiles; all 42 selected/full operators are exposed.

The [ordinary DIS adapter](dev/COMPILED_DIS.md) supplies checked QPM/Aivazis direct
and stationary outgoing densities, with explicit consumer/PDF aliases. Its 169
reference rows and 4,326 saved derivative comparisons pass. Explicit hit-quark
profiles are rejected until their activity masks are qualified. The
[non-FM Berger–Sehgal adapter](dev/COMPILED_COHERENT_BS.md) supplies checked densities
and support-split totals for both pion responses:264 density rows and four
C12 total profiles pass with 1,372 active saved derivative comparisons.

Checked composition now preserves child selections and rejects ambiguous shared
coordinates instead of dropping an unselected dependency. These bounded additions
do not promote owning stochastic integrals or complete tunes; the C12 anchor,
four bounded GVLE profiles and zero globally qualified tunes are preserved.

### Checked DIS, original coherent-pion and diffraction integrals

The [DIS integral adapters](dev/COMPILED_DIS_INTEGRALS.md) expose two finite-bin and
three fresh-total-density C12/proton anchors with checked full/selected operators.
All 182 saved native derivative comparisons pass; the QPM bin's native derivative
evidence covers seven of its 21 active columns. Off-anchor estimates remain
unqualified. These totals are distinct from native adaptive Integral.

The [original Rein–Sehgal adapter](dev/COMPILED_COHERENT_RS.md) covers checked xy
densities and three deterministic total profiles, with 192 native density rows
and 36 XML derivative comparisons. The [Rein diffraction adapter](dev/COMPILED_DIFFRACTIVE.md)
adds current-state densities and five total profiles, including tau and independent
phase/integrator caps: 192 point rows and 334 derivative comparisons pass.
All scientific comparisons reuse verified evidence and unchanged physics kernels.

Final integration passes 58 tests. Derivative availability retains each family's
explicit geometry/rule restrictions and raw status. Default stochastic or
history-dependent native integrals, general nuclear folding and complete tune
closure remain separate. The C12 anchor and four bounded GVLE profiles are
preserved; global nominal/full-XML tune counts remain zero.

## Remaining family interfaces (2026-11-09)

The checked common interface now includes [massless HEDIS](dev/COMPILED_HEDIS.md),
[single-kaon production](dev/COMPILED_STRANGE_KAON.md), and
[Patton CEvNS](dev/COMPILED_CEVNS.md). HEDIS keeps exact LO/NLO channel
anchors and explicit external PDF identities; its 17 XML coordinates are
separate from the five finite-bin kinematic coordinates. Single-kaon totals
retain the three required reactions and explicit shared XML bindings. CEvNS
checks density moments and transfer quadrature independently.

The [acceptance report](../audit/continuous-campaign-2026-11-09/remaining-family-tranche/REPORT.md)
distinguishes live common-operator execution from source-exact reuse of the
expensive NP/PP kaon derivatives. Native default/stochastic integrals, broader
geometry and target profiles, and complete tune qualification remain open.
No native calculation or reference-source change was needed. The C12
regression anchor, four bounded GVLE profiles and zero globally qualified
tunes remain unchanged.

## Weak resonance, photon and dark-electron interfaces (2026-11-09)

[Weak resonance](dev/COMPILED_WEAK_RES.md) now has 17 exact RS/BRS
free-hit density and deterministic-total profiles. Fifteen profiles retain native
XML stencils; the two tau densities retain native values and standalone AD.
[Photon interfaces](dev/COMPILED_PHOTON.md) cover PhotonRES densities and
two finite bins, plus PhotonCOH densities and one bounded C12 complete-support
projection. PhotonCOH has no owning XML coordinates.
[Dark-electron interfaces](dev/COMPILED_DARK_ELECTRON.md) expose both velocity
modes, signed densities, finite/native-YLim projections and fresh totals, keeping
the native distinction between incoming free-electron bits and total-provider Z.

The [combined acceptance report](../audit/continuous-campaign-2026-11-09/resonance-photon-dark-tranche/REPORT.md)
records 96 passing regression tests and 1,896 saved native XML derivative
comparisons. Photon selection bypasses and dark-electron pole/negative-interval
edge cases were fixed during review. No native calculations or raw physics
kernels were changed. These scoped interfaces do not qualify broader targets,
kinematics, stochastic/cache contexts or full tunes. C12, the four bounded GVLE
profiles and zero globally qualified nominal/full-XML tunes are unchanged.

## MK and dark-sector common interfaces (2026-11-09)

The [free MK interface](dev/COMPILED_RES_MK.md) exposes four density/projection
observables at 15 exact regular profiles, with 29 represented XML coordinates.
The [ordinary dark-DIS interface](dev/COMPILED_DARK_DIS.md) exposes densities
and two retained selected-hit W/Q² bins. Its nominal full-bin selection reports
the Cut21 panel tie; maximal regular subsets remain available.
The [dark-neutrino interface](dev/COMPILED_DARK_NEUTRINO.md) exposes explicitly
shared-mass densities and ordinary finite/full-range integrals with all eight
XML coordinates represented. Literal native Default totals stay separate.

The [combined report](../audit/continuous-campaign-2026-11-09/mk-dark-tranche/REPORT.md)
records 82 integration tests plus two manifest regressions and 3,874 accepted
saved native XML derivative comparisons. Dark-DIS inactive/tied bin stencils
remain separate diagnostics. No new native calculations or raw-kernel changes
were needed. Nuclear MK, broader domains, owning native totals and full-tune
closure remain open. C12, four bounded GVLE profiles and zero globally qualified
nominal/full-XML tunes are unchanged.

## Checked dark-elastic, Pais and Bardin interfaces (2026-11-09)

The common compiler now binds [free Ahrens dark elastic](dev/COMPILED_DARK_ELASTIC.md),
[stationary Pais strange QE](dev/COMPILED_STRANGE_PAIS.md), and
[Bardin radiative IMD](dev/COMPILED_BARDIN.md). Their bounded evidence includes
2,921 density rows, 12 ordinary integrals and 1,672 native XML derivative
comparisons. The final nine-file integration suite passed 82 tests without
skips. Bardin owns no continuous physics XML; its empty XML operators confer
no kinematic derivative qualification. Positive converged Bardin point values
remain unqualified. A targeted Pais fixed-zero reverse-AD guard preserves the
raw physics and previously completed comparisons.

The [batch report](../audit/continuous-campaign-2026-11-09/elastic-strange-bardin-tranche/REPORT.md)
records exact scopes, source reviews, provenance and execution receipts. No
new native calls or raw model changes were made. Broader nuclear/integral
profiles, owning native totals and physical tune closure remain open. C12,
four bounded GVLE profiles and zero global nominal/full-XML tunes are unchanged.

## Original headings 1, 15 and 16 closed (10 November 2026)

The [full-heading closure record](dev/HEADING_CLOSURE_1_15_16.md) independently closes the original runtime-inventory, CEvNS, and leptonic/IBD headings. This is 3 of the original 22 headings, with 19 remaining; earlier subproject batches are not counted as completed headings. The inventory accounts for all 86 pinned configurations and 23,102 native cases including helpers. CEvNS covers the full 3,351-ion catalogue and all source-defined branches. Leptonic/IBD includes checked observables, XML operators, native ownership/routing and the repaired Bardin integration decisions.

The final shared regression passed 47 tests, and all three requirement matrices have independent review. Exact ordered Bardin numerical parity is tied to the recorded Darwin arm64 CPU/x64 JAX runtime; guarded and converged profiles remain explicit. C12 and the four bounded GVLE profiles are preserved. Global nominal and full-XML tune qualification remain at zero; other physics, build/asset prerequisites, tune closure and performance obligations retain their original scope.

## Original heading 2 closed (10 November 2026)

The [full XML catalogue](dev/FULL_XML_CATALOGUE.md) has passed independent
review across all 86 configurations, 12,019 factory/helper configurations and
18,950 XML declarations. It records consumer identities, native defaults and
recursive resolution, dynamic coordinates, activity and construction dependencies.
The completed original headings are **1, 2, 15 and 16: 4 of 22**, with 18
remaining. The [current campaign](dev/HEADING_CLOSURE_2_14_18.md) continues
full headings 14 and 18. Catalogue closure does not add numerical physics or
tune qualification; the C12 anchor and four bounded GVLE profiles are unchanged.

## Original headings 2, 14 and 18 closed (10 November 2026)

The [full-heading closure record](dev/HEADING_CLOSURE_2_14_18.md) accepts the
complete XML catalogue, coherent-pion/diffractive coverage, and high-energy
lepton/photon/anomaly-gamma coverage after independent reviews. Coherent
coverage includes RS, BS, finite-mass BS, Alvarez–Ruso and Rein diffraction,
complete physical support, direct source branches, XML operators, native
ownership and routing. The exact public AR adaptive replay passed its unchanged
combined convergence gate; its saved state graph was independently reconstructed.

The [high-energy interfaces](dev/HEADING18_HIGH_ENERGY.md) retain divergent
PhotonRES support explicitly and distinguish physical JAX calculations from the
pinned-platform literal PhotonCOH helper. Final-source migrations reuse saved
native observations; retained failures and source/runtime exclusions remain visible.

The completed original headings are **1, 2, 14, 15, 16 and 18: 6 of 22**, with
**16 remaining**. This counts original headings, not implementation subprojects
or percentage of effort. The C12 anchor, four bounded GVLE profiles and zero
globally qualified nominal/full-XML tunes remain unchanged.
