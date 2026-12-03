# Project context

**2026-11-15 correction and campaign:** [Heading 5 is reopened](PORT_HEADING_STATUS.md) after a native LocalFGM empty-histogram sampler counterexample. **7/22 original headings remain accepted.** Its sealed nonempty-histogram results remain valid in their documented domains. Full headings 6, 7 and 8 are in progress; heading 3 remains deferred for a real EvtLib asset. No new whole-tune qualification is claimed.

The in-progress [general NewQEL interface](NUCLEAR_GENERAL_QEL_PORT.md) distinguishes the conditional-success state law from explicit finite spectral histories. The newly identified SF2D retry exhaustion and unprovided-target zero reset are implemented and under qualification. It also preserves the accepted LocalFGM empty-histogram atom. The Pauli-CDF reduction, optional EffectiveSF component quadrature and resumable public operator execution remain under qualification. Complete source measures, support checks and separate value/derivative gates are retained.

**2026-11-02 GVLE flavor update:** [Four bounded free-H total profiles](TUNE_GVLE_FLAVORS_PORT.md) are accepted at 5, 20 and 80 MeV (+12, -12, +14, +16). The -14/-16 Default lists contain an IBD channel rejected by their selected native model; those inclusive totals remain unsupported. Full tune qualification remains open.

**2026-11-01 reviewed campaign update:** [Six bounded component profiles](REVIEWED_CAMPAIGNS_2026_11_01.md) have passed saved-evidence review. Complete tune qualification remains open; the C12 36-control regression and its gates are unchanged. The resumed tranche uses at most two Sol/Luna subagents.

Established 2026-10-29, Europe/Zurich.

## Current programme decision (2026-10-31)

Implementation began in the authorized execution chat. The
[execution report](INCLUSIVE_PORT_EXECUTION.md) and durable task queue record
incremental packages, reference identities and exact remaining work. The planning
narrative below remains decision context. The user explicitly requested continuing
until the full work is completed. Successive family packages and independent
reviews continue; no complete nominal or full-XML-variation tune is qualified.
[Common model adapters](COMPILED_MODELS.md) now provide selected operators and
explicit component sums alongside the unchanged C12 interface.

The user requested a plan to port all GENIE models/tunes relevant to inclusive
cross sections, for implementation in a later Ultra thread over the weekend.
The [full-port plan](FULL_GENIE_PORT_PLAN.md) now governs that expansion;
[WEEKEND_PORT_HANDOFF.md](WEEKEND_PORT_HANDOFF.md) contains the execution prompt.
XML-configurable controls remain phase one, internal-only knobs phase two.
The scope is a pinned inventory, not all historical/future releases. Include
optional/high-energy/exotic inclusive kernels in the backlog, with explicit
dispositions for event-only code, native placeholders and total-only providers.

The planning pass made no physics changes and ran no new fits. Its bounded
[source inventory](../../audit/full-port-plan-2026-10-31/README.md) found 55
cross-section interface descendants and 43 model-configuration directories;
these include shared implementations, wrappers and placeholders. Runtime
availability/activity and full parameter closure remain the first execution
tasks. GENIE and scanner sources stayed read-only. Preserve the validated
36-control C12 branch while broadening the library incrementally.

The user then authorized starting the new thread at Ultra reasoning and expanded
subagent delegation. The handoff has no project-imposed three-subagent cap;
runtime limits and local heavy-compute coordination still apply.

## User decisions

The user has a student fitting inclusive electron data using numerical
derivatives of genie-xsec-scan. An eight-parameter descent takes hours on her
machine. The requested project is a general standalone differentiable physics
framework, probably JAX, with G21 as its initial application. All continuous
physics parameters must remain in architectural scope, including parameters
outside the initial fit. Intermediate response-surface/emulator acceleration
was explicitly declined.

The repository has been added to the Codex project. The user subsequently
authorized the G21 runtime configuration/parameter dependency export and the
moving-boundary derivative prototype. No remote hosting or publication was requested.

## Current state

- Repository: /Users/pbarham/opt/diff-xsec.
- Initial branch: codex/g21-audit.
- Source audit: [local-g21-2026-10-29](../../audit/local-g21-2026-10-29/manifest.json).
- Static audit remains reproducible with a standard-library Python tool.
- Live audit: [runtime-g21-2026-10-29-v3](../../audit/runtime-g21-2026-10-29-v3/summary.json),
  30 nodes, 55 interactions, 311 distinct registry keys; eight override response checks pass.
- JAX/x64 single moving-boundary and normalized-bin prototype: 20 tests pass.
  [Results and reproduction](RUNTIME_AND_BOUNDARIES.md). C12 QE implementation followed; no full G21 fit yet.
- Local missing CommonPhaseSpaceCuts.xml required an explicit 0.02 GeV² service
  override, checked against the separate legacy fallback. This is an audit-profile
  choice; the student setup remains unresolved.
- Standalone C12 SuSAv2 QE now has native point/bin comparisons, explicit external
  parameter contracts and derivative checks: [report](QE_C12.md),
  [audit](../../audit/qe-c12-2026-10-29/summary.json). 38 tests pass.
- The actual C12 QE tensors are truncated by one q0 row. Strict loading rejects
  them; explicit hash-restricted compatibility reproduces native zero-tail values.
- C12 MEC is implemented with strict inclusive tensors and an active external
  removal-energy shift: [report](MEC_C12.md), [audit](../../audit/mec-c12-2026-10-29/summary.json).
  Shared contraction/bin infrastructure preserves QE native comparisons. The
  full suite has 46 tests. Outer angular/support intersections are now split
  explicitly after a value-only convergence check proved insufficient for gradients.
- General-target and systematic performance benchmarks remain open; C12 nuclear
  folding was implemented in the continuation described below.
- Existing scanner and GENIE trees were read only; their pre-existing edits
  are not part of this repository.

Local reference identities at audit:

| Reference | Commit |
| --- | --- |
| GENIE | b230cbdd6b35bedcd0725cd0962a9ff57d58d695 |
| Scanner | 9c8c71ca9e940fe2d4316f9331ebd9eefbaa7aae |

The manifest records selected-file hashes and source working-tree status.
Neither identity proves what libraries or XML the student uses.

## Inputs still needed for the student's acceptance benchmark

Exact full tune identifier and GENIE build, custom overlays and override method,
scanner invocation and settings, target/kinematic coverage, data and units,
bin/acceptance definitions, covariance, objective, priors and parameter bounds.
The screenshot supplies parameter names and nominal values only; ignore its
partial best fit. These missing inputs do not block the foundation work but do
block a claim that the student's fit has been reproduced.

## Elementary RES/DIS continuation (2026-10-29)

Both elementary kernels and physical W-boundary integrals are implemented:
[RES_DIS.md](RES_DIS.md), [audit](../../audit/res-dis-2026-10-29/summary.json).
There are 18 RES channels on each nucleon, inclusive DIS, one shared Wcut, explicit
normalization/multiplicity dependence, and native ROOT triangle interpolation.
Native evidence covers 468 points and 33 parameter controls at two steps;
all 76 explicit inputs also pass integral finite differences and refinement.
The suite now has 57 tests. The native PDF floor kink and the BW numerical
normalization refinement are documented. A coincident-partition derivative
bug was found by tests beyond the original fit subset and fixed.

## Nuclear RES/DIS continuation (2026-10-29)

[NUCLEAR_RES_DIS.md](NUCLEAR_RES_DIS.md) records the C12 nuclear fold and complete
four-component point interface. The fold exposes 97 inputs, retains native
histogram fill/bin conventions, integrates moving radial shells and resolves
W-boundary intersections in momentum as well as angle. The default FermiMover
uses remnant masses; the RFG removal-energy setting is inactive in RES/DIS.
There is no extra conditional accepted-state normalization in this scanner
path, correcting the earlier proposed work description.

The default scanner caches AGKY suppression and evaluates it at reconstructed
Wo; the direct path calls the hadronizer at physical W. Both modes are explicit
and separately compared. The cached spline is rebuilt inside AD. A point that
matched an inclusive direct native kernel initially disagreed with the default
scanner DIS by about 8%; this was traced to that joining contract, not adjusted
by normalization. The 100-input complete interface keeps shared constants and
removal energy connected, and rejects a total if any required component fails.

## Next work

Construct finite experimental energy/solid-angle bins for the complete model,
using the student's observable definitions when available. Establish timings
and a covariance-weighted numerical budget, then synthetic fit closure before
claiming the student's fit has been reproduced.
C12 QE/MEC are validated fixed-table components; microscopic tensor/PDF
parameters, other targets, the full parameter catalogue and student fit remain
open. The student-specific inputs above are still needed for fit acceptance,
but do not block numerical/physics foundations.

## Prepared fit continuation (2026-10-30)

The user authorized aggressive optimization for the four-spectrum trial. [FAST_C12_FIT.md](FAST_C12_FIT.md) describes exact RES factorization, live DIS spline moment sums and a checkpointed eight-control benchmark. Fixed physics inputs are prepared explicitly; no scanner-output emulator was introduced. The first quadrature attempt failed Wcut derivative refinement and stopped before descent. General parameter scope and moving-boundary support remain in the original observable.

The first 50-step diagnostic now completes: chi2/N 10.912565 -> 4.534915, about 2 seconds after preparation on the M5 Pro. This is a bounded trial with random errors, not a converged tune. The [receipt](../../audit/fit-c12-2026-10-30/README.md) includes preparation/memory costs and validation.

## User steering after the first fit (2026-10-30)

Exact reproduction of the student's optimum is not required. Extend to all G21 parameters, preserving the distinction between exposed inputs, active physics, discrete choices and missing tensor-internal dependencies. [Next milestone](ALL_G21_PARAMETERS.md). Future data-comparison panels must include a small chi-square/dof box; shared-fit effective dof are allocated and labelled explicitly.

## XML-first scope and generic fit implementation (2026-10-30)

The user narrowed phase one to XML-configurable controls and explicitly deferred
internal/hard-coded knobs to phase two. This supersedes the immediate microscopic
tensor recommendation. A model's optional `GetParamDef` inputs remain XML controls
even when absent from baseline XML; constants with no XML read remain phase two.

[XML_PARAMETER_CATALOGUE.md](XML_PARAMETER_CATALOGUE.md) records the general native
configuration extractor, tested on G21/EM and G18 weak lists, with provenance,
selectors, non-registry tables, lexical reads and unresolved configurations.
It discovered the ambient setup script's base-config GXMLPATH override; separate
explicitly clean profiles resolve the intended tune XML. No GENIE/scanner files
were changed. Registry presence and configured reachability are not runtime activity.

The first two roadmap steps are implemented: a canonical 36-control G21 EM C12
fit ledger/specification and dependency-based preparation. The exact path now
keeps AGKY controls live and optionally recomputes MEC tensor coordinates;
broader supported selections use the general fold. Cache receipts, bounds,
unsupported categories and derivative refinement remain explicit. An expanded
descent and finer-grained RES/DIS caching are subsequent work, not completed
results of this configuration/interface milestone.

## Expanded descent (2026-10-30)

The user authorized increasing the free parameters before adding data.
[XML_DESCENT.md](XML_DESCENT.md) records eleven controls (the original eight,
two KNO coefficients and C12 removal energy) and a matched eight-control trial,
both at 250 accepted steps. Final chi2/N is 3.461342 versus 3.545274. All
initial/periodic/final value and gradient checks pass. Both remain unconverged
and reach the example Wcut lower bound of 1.69 GeV. Plot dof are explicitly
conditional on this bound being fixed; full unconstrained diagnostics remain
available. DIS/NRB are still exactly degenerate. The hot loss/gradient call is
about 7.8 ms, with preparation/loading/memory costs recorded separately.

A projected-step and feasible-finite-difference repair permits progress along
the box boundary. Final runs resume validated checkpoints; the initial
continuations and completed 50-step expanded snapshot are preserved. The next
same-data work is to resolve the Wcut restriction and redundant scale direction
before treating the endpoint as an optimum or enlarging the data set.

## Moving Wcut continuation (2026-10-30)

[MOVING_WCUT_FIT.md](MOVING_WCUT_FIT.md) removes the 1.69-GeV example restriction
using independently refined native-kernel W/Wo Gaussian measures with explicit
boundary derivatives. The eleven-control route takes 28--29 ms per loss and
gradient. All nine tested cuts from 1.1 to 1.7 GeV pass value/gradient checks;
native component comparisons pass at 1.69, 1.6 and 1.4 GeV. Other XML selections
retain the general moving-boundary route and unfrozen dependencies.

The same-data continuation reaches chi2/N=2.77387; its final 250 steps take
37.01 seconds including periodic refinement. It crosses the old bound, then
ends at Wcut=1.79015 GeV. Native cached-join jumps require explicit branch
search, and a native positive-mean constraint is active. Conditional dof boxes
are included on all data panels; no convergence is claimed.

An endpoint scanner-reference check fails because GENIE's direct KNO Gamma
evaluation becomes nonfinite at the fitted neutron coefficient. Restoring
only that coefficient gives finite, matching components. The stable standalone
prediction is therefore a diagnostic, not an accepted GENIE tune. Resolve
native numerical stability before exporting it; no native source was changed.
Failed checks and their resumed continuations remain in the evidence snapshot.

## GENIE compatibility constraint and fresh descent (2026-10-30)

The user requires fits to remain within the unmodified GENIE implementation's
numerical domain. [GENIE_COMPATIBLE_FIT.md](GENIE_COMPATIBLE_FIT.md) implements
coupled alpha/beta/Levy/Wcut feasibility checks over the entire relevant KNO
W range, including cache construction. The stable standalone kernel cannot
authorize parameters outside that domain. Native boundary/control tests pass
and reject the previous broken endpoint. Neither reference repo was changed.

A fresh nominal-G21 eleven-control run reaches chi2/N=2.747917 after 500
accepted steps, with finite matching native KNO and scanner component checks
at an intermediate boundary checkpoint and the endpoint. It has 119.82 s of
recorded accepted-step work and 30.91 ms hot loss/gradient calls. A MEC kink
triggered a central-FD failure after 259 steps; the saved checkpoint was
resumed with explicit tensor regions and passed one-sided checks. The plots
label that restart and retain conditional shared-panel dof. This is still a
step-budget diagnostic, not a global optimum or a covariance-based tune.

## All-supported-XML functionality fit (2026-10-30)

[ALL_XML_FIT.md](ALL_XML_FIT.md) adds live sparse quadrature and a checkpointed
runner selecting all 36 reviewed XML controls together. The same 250 points,
random errors and no-prior objective are retained. Ten accepted steps reduce
chi2/N from 10.912582 to 4.075780; local-linear rank 34 gives nu=216 and
chi2/nu=4.717338. This is a functionality test, not a converged tune. NUCL-R0
is essentially flat locally; DIS/NRB remain degenerate.

All-column finite differences, dataset-wide value/gradient refinement,
three native KNO checkpoints and separate endpoint scanner RES/DIS comparisons
pass. The failed order-12 preflight and resumed histories are retained. Median
three-worker step time is 70.89 s, with 950.74 s total accepted-step work;
setup, refinement and native checks are separate. All free dependencies remain
live, including BY/PDF, width-limit normalizations and the nuclear measure.
The full path is slower than the eleven-control cached specialization. The
user intends dataset expansion after this functionality test.

## Optimized live XML fit (2026-10-30)

[ALL_XML_OPTIMIZATION.md](ALL_XML_OPTIMIZATION.md) shares current-parameter
normalizations/splines with exact derivative propagation, compiles the nuclear
topology weights, removes irrelevant RES momentum partitions, reduces DIS
integration subdivisions while keeping the native 300-knot spline, and reuses
accepted line-search gradients. All 36 controls and native constraints remain
live and unchanged in scope. Same-data ten-step chi2/N is 4.075608 versus the
baseline 4.075780; chi2/nu=4.717139 with nu=216. Median three-worker step time
falls from 70.89 to 11.03 s (6.43x). Recorded accepted-step work is 139.36 s;
setup, refinement and native checks are separate. All-column finite differences,
dataset-wide refinement, native KNO and endpoint RES/DIS checks pass; 119 tests
pass. The experiment still does not claim convergence or remove weak directions.

## Local structural optimization (2026-10-30)

[LOCAL_STRUCTURAL_OPTIMIZATION.md](LOCAL_STRUCTURAL_OPTIMIZATION.md) implements
fused geometry pullbacks, exact angular contraction, two-level qualified RES
primitives, optional adaptive rules and projected damped Gauss-Newton. The
x-ordered DIS prototype passes bounded checks but is slower and remains
experimental. Accelerator/custom-kernel work was explicitly excluded.

Same-data median L-BFGS steps fall from 11.03 s to 5.26 s without preparation,
or 2.83 s with RES primitives; all 36 controls and native constraints remain
live. Ten-step chi2/N is 4.075611, reproducing 4.075608. Preparation took 490.34 s
and final plans use 3.21 GB; its break-even against the new direct path is about
202 warm evaluations. Direct Gauss-Newton reaches chi2/N=3.722758 after two
steps/10.34 s of descent; prepared Gauss-Newton reaches 2.761811 after ten
steps/39.68 s, with local nu=215 and chi2/nu=3.211408. These remain step-budget
diagnostics. All 175 tests, full-data refinement, finite/directional derivatives,
native KNO and separate endpoint RES/DIS comparisons pass. The
[audit](../../audit/local-structural-2026-10-30/README.md) preserves measured costs,
optional/slower prototypes, source identities and inspected chi2/dof plots.

## Direct RES and profiled optimization (2026-10-30)

[DIRECT_OPTIMIZER_ROUND2.md](DIRECT_OPTIMIZER_ROUND2.md) implements all five local
investigations: adaptive trust-region GN, exact nonnegative QE/MEC/RES amplitude
profiling, W-outer direct RES, exact live-Q2 PDF slicing/panel diagnostics, and
current-topology point batching. All 36 XML controls and native constraints are
preserved. Profiled amplitudes remain fitted, and full-model Jacobians determine
local dof. Unsupported profile branches fall back explicitly to full-coordinate
GN; future moving nuclear dependencies unsupported by W-outer RES are rejected.

Paired fresh 250-point AD medians are 4.8076 s original direct, 3.1032 s W-outer
RES plus scalar DIS, and 3.0033 s with batched DIS. Batching adds only 3.3% to
the full workload and has substantial early compilation cost, so scalar DIS
remains the recommendation. Exact PDF slicing and panel selection showed no
useful runtime improvement and remain experiments. Small executable compilations
are retained with JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.

The selected new direct path with fixed GN reproduces chi2/N=2.761951 in
43.70 s of descent work, versus 2.761804/63.30 s for the original direct path.
Adaptive GN alone reaches only 2.865980 in ten steps and is not the preferred
standalone optimizer. The first profiled trial (2.615075/31.37 s) is retained as unpromoted: an
independent stronger reference found a 0.021685-sigma PDF-floor derivative error
against the unchanged 0.02 gate. The replacement uses join strides 4/2, reaches
2.656208 in 41.35 s, and reaches the common 2.8 target in 18.43 s versus 58.50 s
originally. These are bounded
functionality runs, not convergence claims; setup/refinement and first-use
compilation must not be conflated with warm physics throughput.

## Longer constrained Gauss–Newton descent (2026-10-30)

[LONG_GAUSS_NEWTON.md](LONG_GAUSS_NEWTON.md) extends the selected direct/profiled
fit to 100 recorded steps, including numerical and compatibility-domain restarts.
All 36 controls remain fitted. Same-data chi2 falls from 664.0520 at ten steps
to 528.8371 (20.36%); chi2/N=2.115348 and conditional local chi2/dof=2.403805
with nu=220. It is still improving at the step budget, not converged. The final
31-recorded-step stage costs 226.16 s of descent work (7.27 s median nonlinear
step), 493.56 s including setup and periodic checks. Independent final validation
adds 162.27 s. Selected-path recorded step work totals 1130.93 s; failed rule
trials and discarded higher-Wcut exploration are additional retained work.

The longer path required stronger RES/DIS quadrature: initial 5% objective-
gradient gate failures are retained, not suppressed. Final all-point stronger
refinement, all-column finite differences, full-data profile directions, native
KNO and separate sampled RES/DIS comparisons pass. Fifty focused tests pass.

Native KNO checks exposed an uninitialized `fForceNeuGenLimit` member in the
locked GENIE AGKY class: identical inputs produced cap-10 and cap-18 results.
The higher-Wcut endpoint (chi2=531.5385) is explicitly unpromoted despite its
own passing endpoint comparison. Without modifying GENIE, the fit now enforces
Wcut <= Mn+10*m_pi-1e-8 = 2.335267203 GeV, where inclusive suppression is
insensitive to those observed cap choices. The fresh final stage starts from
the last safe saved physical vector, with no old qualification/optimizer state
imported. It passes 8,260 native evaluations and exact cap agreement on 8,310
sampled points. This does not repair native undefined behavior or validate
exclusive hadronization. Wcut and BY-A/B bounds are active at the final point.

`--start-from` provides source-matched numerical restarts, while
`--start-parameters` accepts an explicit physical vector and resets/requalifies
under the current model/domain. The audit separates selected and rejected paths;
the combined plotting history is never used as an optimizer checkpoint.

## Exact DIS performance pass (2026-10-31)

[PERFORMANCE_ROUND3.md](PERFORMANCE_ROUND3.md) reduces repeated native spline
arithmetic, fixed PDF triangle interpolation and W-boundary sorting inside AD.
The current topology supplies endpoint identities only; physical endpoints,
histogram/atom probabilities and native join coefficients retain their exact
parameter dependence. No numerical rules, native guards or 36-control scope
change. The old interpolation and sorted geometry remain independent references.

The full late-fit value/all-column benchmark improves from 6.753 to 5.611 s at
three workers, and to 5.054 s at six workers. All 250 points are recomputed per
timed call; compilation/warm-up and checkpoints are identified separately.
Matched ten-step continuations from the prior endpoint take 72.636/52.007 s of
descent work, and 202.089/172.672 s for the full commands. Their chi2 histories
agree within 2.22e-13, with identical trial decisions, ending at 527.500368.
Generic defaults remain unchanged; six workers is a local measured choice.
The performance audit retains the original source identity, intermediate
ablations, full-gradient parity, validation and plot receipts.

## Fused x-outer DIS continuation (2026-10-31)

[PERFORMANCE_ROUND4.md](PERFORMANCE_ROUND4.md) records a further local gain:
fresh full-250 value/all-36-column evaluation 4.871 -> 3.097 s, matched ten-step
Gauss-Newton work 52.951 -> 31.995 s, both at six workers. The selected direct
x-outer fold reuses structure functions across momentum panels and applies the
exact logarithmic momentum transformation. Full discrete AD retains moving
nodes/weights/endpoints and the native histogram/spline derivatives. The final
chi2 is 527.499603 (conditional local dof 221), versus 527.500368 with the previous
code; no convergence or improved physical optimum is claimed.

The selected numerical rule is explicit, independently refined and subject to
the original gates. Cheap discrete rules and a continuous-gradient experiment
were not promoted when their checks failed. See [DIS_X_FUSED.md](DIS_X_FUSED.md)
for the derivative distinction and the audit for successful and failed receipts.
Native GENIE/scanner references, all 36 XML controls, the optimizer and the Wcut
compatibility restriction are unchanged.

## Direct x-coordinate contraction (2026-10-31)

[PERFORMANCE_ROUND5.md](PERFORMANCE_ROUND5.md) records an algebraic optimization
at unchanged quadrature: fresh full-250/all-36 evaluation 2.885 -> 2.399 s,
matched ten-step descent 33.197 -> 27.051 s, both at six workers. The median
nonlinear step is 2.660 s. Complete short commands take 128.183/121.527 s because
setup/refinement dominate. The histories agree to roundoff, ending at
chi2=526.247362 (conditional local dof 221), with all trial decisions unchanged.

The fused fold contracts the finite-mass angular density directly in x and
cancels W/x and log-momentum Jacobian factors before ordinary AD. Native
positivity and all moving dependencies remain live. Endpoint sharing is tested
but default-off after failing to improve full-workload timing. The W-coordinate
contraction is retained as a reference; no GENIE compatibility rule changes.
See [DIS_X_CONTRACTION.md](DIS_X_CONTRACTION.md) and the audit for validation.

General QPM/BY structure functions and direct QPM/Aivazis densities are
independently reviewed; see [DIS densities](GENERAL_DIS_CROSS_SECTIONS.md).
All represented XML controls, PDF aliases, off-shell masses and standalone
execution have bounded evidence. [Two CC finite bins](GENERAL_DIS_INTEGRALS.md)
also pass native-node, derivative and refinement checks. Broader full-support profiles, nuclear folds and tune closure remain active work. The original
C12 implementation and its 36 controls are unchanged.

The latest bounded additions include [live nuclear histogram quadrature](NUCLEAR_HISTOGRAM_QUADRATURE.md),
[empirical MEC shape](EMPIRICAL_MEC_PORT.md), and MK angular/massless-current
profiles in the [weak resonance report](WEAK_RES_PORT.md). Fixed-radius nuclear
folds, broader empirical rate closure, further MK profiles and general DIS/AGKY/KNO
qualification are active. Native DIS total-integrator failures remain separate
from the pure integral's refinement. No full tune is qualified.

The latest bounded qualifications add the [full-support CC DIS profile](GENERAL_DIS_FULL_INTEGRALS.md),
[empirical weak MEC reweighting](EMPIRICAL_MEC_REWEIGHT_PORT.md), MK outgoing-lepton
point projection, and [separately checked CEvNS integrals](CEVNS_INTEGRALS_PORT.md).
Native adaptive DIS totals, other profiles, nuclear folds and full-tune closure
retain their separate open status.

The [general DIS outgoing-lepton point projection](GENERAL_DIS_PROJECTION.md)
now has120 native points, complete represented XML evidence and isolated execution.
[Normal empirical NC MEC](EMPIRICAL_MEC_NC_PORT.md) is qualified with its
selected nuclear Ahrens/QELXSec child and all10 XML controls. Empirical reweight
panel repairs preserve accepted nominal values; the reproduced near-root numerical
derivative case remains explicitly unqualified. The [DIS integration report](GENERAL_DIS_FULL_INTEGRALS.md)
records an exact-duplicate-cut derivative repair and its old-native-evidence bridge;
full NC/EM acceptance remains pending. No full tune is qualified.


[MK free-nucleon totals and three outgoing-lepton bins](WEAK_RES_PORT.md)
now have bounded native/refinement/gradient qualification: 30 XML coordinates
for two E=1.5 GeV total operators, and 29 coordinates for three E=5 GeV bins.
The NC supported-density integral is explicitly distinct from the failing
literal native NC total. The named NoPauliBlock/MKCC/MKEM/Galster/Dipole,
UseAuthorCode=false profile has 262 native configurations, 13 focused tests
and four isolated standalone cases. Nuclear folds, alternative providers,
author-code totals/bins and cached totals remain separate work.

[Original Rein–Sehgal coherent pion](COHERENT_RS_PORT.md) adds 192 native
points, three full xy totals, all three active XML controls at two derivative
steps, and three interior energy derivatives. Independent native adaptive totals
agree within 3.39e-10 relative; isolated values/JVP/VJP pass without GENIE/ROOT.
The original scalar adaptive tolerance discrepancy remains documented, and the
default Vegas procedure is not qualified. Other coherent models, Rein diffraction
and full named-tune closure remain open; the C12 implementation and its 36 controls
are unchanged.

The [portable LHAPDF grid profile](LHAGRID_PORT.md) now has37,240 native values,
four regular-coordinate derivative stencils, eight focused tests and four isolated
eager/JIT/JVP/VJP cases. It covers the exact external cteq6 member0 single-Q-subgrid
logcubic/ForcePositive1 profile in-grid. HEDIS and full high-energy tune closure
remain separate work.

[General AGKY and KNO](GENERAL_AGKY_KNO.md) now have a sealed bounded package:
all37 AGKY,66 uncached-KNO and39 cached-factor XML controls, finite-W histogram
integrals, source/status bridges and38 isolated cases. The seal verifies733 native
configurations and679,298 rows. Cached cross-section integrals and full tune
composition remain open.

[Full-support DIS NC and EM profiles](GENERAL_DIS_FULL_INTEGRALS.md) now pass
all27 XML coordinates at two derivative steps, independent refinement and isolated
execution. Each seal verifies112 native receipts and runtime/configuration identity;
large scientific caches remain local with versioned payload hashes. The exact
E10 C12/proton, SF/PDF-floor0.91/0.86 profiles do not qualify default-floor tunes,
native adaptive Integral results or nuclear folds.

[Bardin radiative inverse muon decay](BARDIN_IMD_PORT.md) now has sealed
converged and native-QK31 integral profiles: six fixtures and 36 kinematic finite
differences per profile, plus 18 isolated cases. The native-QK31 density matches
1,296 native points. The broad converged-profile boundary discrepancy and the
limited scalar native-adaptive comparison remain explicit; complete tune closure
is still open.

The latest bounded nuclear QE, stationary nuclear RES, MK-bin and diffraction
seals are indexed in [the execution report](INCLUSIVE_PORT_EXECUTION.md). They add distinct value/derivative/operator evidence;
state averages and complete-tune qualification remain separate gates.

[The narrow cached-KNO integral](GENERAL_AGKY_KNO.md) now has its own all66-XML seal, native
value/derivative refinement and isolated execution checks. Broader bins, full
totals and tune/nuclear composition remain separate work.

[HEDIS LO density](HEDIS_PORT.md) now has a bounded all17-XML continuous-profile seal,
six discrete value profiles and four isolated operator cases. The ledger also
indexes stationary nuclear RS/BRS integrals and separate muon/tau diffraction
totals. HEDIS integrals/NLO and complete-tune closure remain open.

[Flux and target-number mixtures](FLUX_MIXTURE_OBSERVABLES.md) now have a reusable observable interface with live normalization, explicit units, unweighted required-child checks and a bounded H/C NuElectron native/analytic derivative certificate. CompiledSum mixtures, moving energy thresholds and complete tune qualification remain open.

[Ordinary dark-DIS finite bins](DARK_DIS_INTEGRALS_PORT.md) now have two independently reviewed stationary C12 selected-hit profiles: all28XML coordinates,112two-step checks,12/20rule refinement and isolated operators pass. Full totals, nuclear motion and complete tune qualification remain open.

[Full-support coherent-photon projection](PHOTON_COHERENT_INTEGRALS.md) is independently accepted for C12,+14 at100TeV: value/log-energy derivative refinement,516096native density rows,two derivative steps and isolated operators pass. This qualifies the deterministic full-support density projection; owning native Integral and full tunes remain separate.

The [general named SuSAv2 QE compiled adapter](COMPILED_SUSAV2_QE.md) is independently accepted for the saved C12/Ar40 point/bin profiles. Ten isolated operator profiles, three direct-value checks and38sealed native derivative comparisons pass with no native resampling. Numerical availability remains separate from native qualification; Default, general geometry and owning totals remain unqualified.

[Explicit component-sum flux observables](COMPONENT_FLUX_MIXTURES.md) now preserve every required channel before weights and sums. The bounded GVLE Default anti-nue H1 native-total flux profile passes all7XML and4experimental derivatives,29native configurations and5guarded operator modes; normalized single-target abundance cancels exactly. Moving energy thresholds and complete tune qualification remain open.

The [baseline SuSAv2 MEC compiled adapter](COMPILED_MEC.md) is independently accepted for five saved point/bin profiles, with 20 tests and 54 two-step native derivative comparisons. No native science was repeated. Weak profiles require the explicit diagnostic tensor; the original weak asset, optional W maps, owning totals and full tunes remain unqualified.

The opt-in [checked component sum](CHECKED_COMPONENT_SUMS.md) preserves actual child value and gradient statuses, including failures that a finite raw kernel could conceal. Twenty-five tests and the saved 59-energy GVLE H1 recipe pass; public values and operators remain bitwise identical on the valid recipe. This adds no physics or tune qualification. Legacy composition remains unchanged.

The [full-support single-kaon reaction sum](STRANGE_KAON_REACTION_INTEGRALS.md) is independently accepted at C12, positive muon neutrino and E=2 GeV: NN, NP and PP are complete and disjoint for this selected process list. The sum is 1.209859172262931e-12 GeV^-2 per nucleus; all six XML derivatives, all-axis refinement and saved additive direct/JIT/Jacobian/JVP/VJP evidence pass. Actual child statuses/errors are preserved. This adds 98 native configurations to the unchanged accepted NN evidence; owning stochastic Integral, wider profiles and full tunes remain unqualified.

The [named SuSAv2 QE default-domain projection](SUSAV2_DEFAULT_DOMAIN.md) is independently accepted for Ar40 electrons at E=1 GeV: required proton/neutron contributions sum to 0.2732278122998032 GeV^-2 per nucleus. All 28 two-step native species-coordinate checks, ten isolated modes and independent full-domain measure reconstruction pass. The seventh XML coordinate, NSV-Q3Max=2 GeV, is locally inactive. Original tensors, source scaling and cut semantics are preserved; algorithm Default construction, stochastic owning Integral and full tunes remain separate.

The [complete matched nuclear QE radial value](NUCLEAR_QEL_RADIAL_PORT.md) is independently accepted for the explicit C12 muon-neutrino E=0.8 GeV fixture: all 1,564 radial nodes pass, with native/pure relative difference 1.45e-10. Separate full p64 and r8 pure refinements change the result by 2.95e-8 and 6.00e-10. Remaining angular-axis refinement, nuclear XML/FF gradients, owning Integral and full tunes are not promoted.

The [SuSAv2 MEC EM default-domain projection](SUSAV2_MEC_DEFAULT_DOMAIN.md) is independently accepted for Ar40 electrons at E=1 GeV: one inclusive response gives 0.043042090915534056 GeV^-2 per nucleus. All 14 native two-step XML checks, five isolated modes, independent guard-area and 64,897,458-row arithmetic checks pass. The original EM asset and native target scaling are preserved without pair duplication. Optional profiles, original weak-reader failure, stochastic owning Integral and full tunes remain separate.

The [bounded nuclear QE R0 derivative](NUCLEAR_QEL_R0_BOUNDARY.md) now passes for the separate active-cutoff R0=.7 fm C12 fixture. Full live-rule AD agrees with an independently reconstructed native boundary reference to 1.94e-7 relative. This uses the source-derived normalized-boundary identity, with the native radial expectation and exact endpoint; nominal R0=1.4 relative tail accuracy, generic nuclear gradients, joint five-axis convergence and full tunes remain unqualified.

The [complete-support coherent AR total](COHERENT_AR_FULL_TOTAL_ACCEPTANCE.md) is independently accepted at C12, +14 NC, E=1 GeV: all 4,032 outgoing nodes, three value/energy-derivative refinements, two complete native energy stencils and 30 isolated panel operators pass. The native total is 1.002230793773668e-12 GeV^-2 per nucleus. This selected scalar-energy certificate has zero active owning physics XML controls; general constant-tree derivatives, native COHXSecAR Integral and full tunes remain unqualified.

The [compiled full-domain QE/MEC subset](COMPILED_TENSOR_TOTALS.md) is independently accepted for Ar40 electron EM at 1 GeV: three required rows, eight shared/owning XML coordinates, 20 actual isolated operators and 42 focused tests. Raw gradient qualification is retained; this subset does not qualify a complete tune or the stochastic owning Integral.

The [complete nuclear QE angular value refinement](NUCLEAR_QEL_RADIAL_ANGULAR.md) is independently accepted over all1564 radii at fixed r4/p32. The orientation/transfer/azimuth rule doubles to32/64/48; the complete value changes by 1.16e-12 relative. Joint finest-rule convergence and integrated gradient/tune qualification remain separate.

The [bounded nuclear-control pilots](NUCLEAR_QEL_BOUNDED_CONTROLS.md) are complete: two full radial measure rules and five conditional derivative cases. The coarse r4 normalization derivative misses its gate, while r8 passes; complete folded nuclear gradients and moving-interface terms remain unqualified. Measured warm cost is 19.55 seconds per conditional radius.

The [nominal R0 continuous-boundary reference](NUCLEAR_QEL_R0_NOMINAL_REFERENCE.md) is independently accepted at 1.85e-7 relative to the native-derived composition. The literal finite-rule r4/r8 AD limitations remain, both one-ulp geometry conventions are explicit, and no production derivative or full-tune qualification changed.

The [dark-DIS owning-state value pilot](DARK_DIS_OWNING_VALUE_PILOT.md) matches native and pure kernels over 13416 full-support nodes for one selected C12 u-valence row. Order2 to 4 changes the total by 0.2338%, so convergence, the 16-row sum, gradients and full tunes remain open.

The [nuclear QE derivative campaigns](NUCLEAR_QEL_FF_ANCHOR.md) now include complete 42-coordinate momentum (B), angular (D) and radial (C64) refinements for the retained C12 fixture. All three individual gates pass. The [SRC/cutoff anchor](NUCLEAR_QEL_BOUNDED_CONTROLS.md) is complete at its base rule. Joint finest-rule convergence, generic nuclear-control refinements, native fullfold derivatives and full tunes remain open. The [four-campaign checkpoint](../../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/REPORT.md) is complete. The subsequent [single p64 removal diagnostic](../../audit/continuous-campaign-2026-11-02/radial-M1-qphi-p64-execution-review/REPORT.md) also completed: the scaled momentum derivative gap remains 7.55986e-6 against a 1e-7 gate after q/phi refinement. The subsequent [response attribution](../../audit/continuous-campaign-2026-11-02/radial-removal-attribution-review/REPORT.md) completed in 135.6 active seconds and localized the gap to explicit removal response below the fixed q0/Pauli join; the larger upper node/weight changes cancel. The subsequent [support-aligned tranche](../../audit/continuous-campaign-2026-11-09/removal-support-tranche/REPORT.md) identifies that feature and passes all 24 cases: dense/nearby momentum refinement and dense two-step removal/radius finite differences. The dense scaled removal gap falls to 1.97e-12. The opt-in split preserves default behavior; full radial/native derivative and tune qualification remain open.

The [bounded nuclear forward-AD pilot](NUCLEAR_QEL_BOUNDED_CONTROLS.md#forward-differentiation-cost-pilot) matches the saved five-column reverse derivatives at two radii, with measured cost and raw markers retained. Three additional join-region bridges and full folded gradient/refinement work remain separate.

The [selected dark-DIS value refinement](DARK_DIS_VALUE_REFINEMENT.md) now passes both empirical axis gates at q12/x12. The explicitly overlaid profile remains separate from native default XML aliases; gradients, the full channel sum and owning Integral/tune qualification remain open.

The [compiled free CCQE adapter](COMPILED_FREE_CCQE.md) now exposes the full COM density, transformed Q² density and explicit support-split total with all 42 XML coordinates and selected/full Jacobian/JVP/VJP. Ten focused tests, 14 existing-adapter regressions and three guarded standalone profiles pass. Saved native evidence is reused with checked source/cache identities; no native calculation was repeated. The unsplit native owning Integral, nuclear folds and complete tunes remain separate obligations.

The [selected dark-DIS Cut21 follow-up](../../audit/continuous-campaign-2026-11-09/parallel-tranche/dark-cut21/REPORT.md) closes the fixed-profile PDF/clipping regularity proof and independent x refinement, with two native finite-difference steps across 386,880 owning-density rows. This qualifies the selected continuous-density derivative at the explicit overlay28 point. Raw finite-rule gradient status remains 7; the old coincident-cut finite rule, full28 operator, default26 map, full16-row sum and native adaptive total are not promoted.

The [30-case prejoin-radius continuation](../../audit/continuous-campaign-2026-11-09/parallel-tranche/prejoin/REPORT.md) adds an opt-in `q0-forward` momentum split on the q₀-controlled side of the join. All 31 momentum-refinement, two-step radius-FD and retained-value gates pass at the failing radius and two nearby anchors, including the zero-join postjoin case. The center scaled radius gap falls from 7.46e-6 to 1.12e-10 against the unchanged 1e-7 gate. Default and earlier `pauli-forward` paths remain bit-identical on the regression matrix. This closes the bounded prejoin case; general branch coverage, full radial/native derivative qualification and complete tunes remain open.

### Outgoing CCQE and two family adapters

The [free CCQE outgoing extension](FREE_CCQE_OUTGOING.md) supplies the energy
spectrum and finite energy/angle integrals, including both massive-tau branches.
Eighteen native finite-bin values and 336 two-step XML derivative comparisons
pass in the declared profiles; all 42 selected/full operators are exposed.

The [ordinary DIS adapter](COMPILED_DIS.md) supplies checked QPM/Aivazis direct
and stationary outgoing densities, with explicit consumer/PDF aliases. Its 169
reference rows and 4,326 saved derivative comparisons pass. Explicit hit-quark
profiles are rejected until their activity masks are qualified. The
[non-FM Berger–Sehgal adapter](COMPILED_COHERENT_BS.md) supplies checked densities
and support-split totals for both pion responses:264 density rows and four
C12 total profiles pass with 1,372 active saved derivative comparisons.

Checked composition now preserves child selections and rejects ambiguous shared
coordinates instead of dropping an unselected dependency. These bounded additions
do not promote owning stochastic integrals or complete tunes; the C12 anchor,
four bounded GVLE profiles and zero globally qualified tunes are preserved.

### Checked DIS, original coherent-pion and diffraction integrals

The [DIS integral adapters](COMPILED_DIS_INTEGRALS.md) expose two finite-bin and
three fresh-total-density C12/proton anchors with checked full/selected operators.
All 182 saved native derivative comparisons pass; the QPM bin's native derivative
evidence covers seven of its 21 active columns. Off-anchor estimates remain
unqualified. These totals are distinct from native adaptive Integral.

The [original Rein–Sehgal adapter](COMPILED_COHERENT_RS.md) covers checked xy
densities and three deterministic total profiles, with 192 native density rows
and 36 XML derivative comparisons. The [Rein diffraction adapter](COMPILED_DIFFRACTIVE.md)
adds current-state densities and five total profiles, including tau and independent
phase/integrator caps: 192 point rows and 334 derivative comparisons pass.
All scientific comparisons reuse verified evidence and unchanged physics kernels.

Final integration passes 58 tests. Derivative availability retains each family's
explicit geometry/rule restrictions and raw status. Default stochastic or
history-dependent native integrals, general nuclear folding and complete tune
closure remain separate. The C12 anchor and four bounded GVLE profiles are
preserved; global nominal/full-XML tune counts remain zero.

## Remaining family interfaces (2026-11-09)

The checked common interface now includes [massless HEDIS](COMPILED_HEDIS.md),
[single-kaon production](COMPILED_STRANGE_KAON.md), and
[Patton CEvNS](COMPILED_CEVNS.md). HEDIS keeps exact LO/NLO channel
anchors and explicit external PDF identities; its 17 XML coordinates are
separate from the five finite-bin kinematic coordinates. Single-kaon totals
retain the three required reactions and explicit shared XML bindings. CEvNS
checks density moments and transfer quadrature independently.

The [acceptance report](../../audit/continuous-campaign-2026-11-09/remaining-family-tranche/REPORT.md)
distinguishes live common-operator execution from source-exact reuse of the
expensive NP/PP kaon derivatives. Native default/stochastic integrals, broader
geometry and target profiles, and complete tune qualification remain open.
No native calculation or reference-source change was needed. The C12
regression anchor, four bounded GVLE profiles and zero globally qualified
tunes remain unchanged.

## Weak resonance, photon and dark-electron interfaces (2026-11-09)

[Weak resonance](COMPILED_WEAK_RES.md) now has 17 exact RS/BRS
free-hit density and deterministic-total profiles. Fifteen profiles retain native
XML stencils; the two tau densities retain native values and standalone AD.
[Photon interfaces](COMPILED_PHOTON.md) cover PhotonRES densities and
two finite bins, plus PhotonCOH densities and one bounded C12 complete-support
projection. PhotonCOH has no owning XML coordinates.
[Dark-electron interfaces](COMPILED_DARK_ELECTRON.md) expose both velocity
modes, signed densities, finite/native-YLim projections and fresh totals, keeping
the native distinction between incoming free-electron bits and total-provider Z.

The [combined acceptance report](../../audit/continuous-campaign-2026-11-09/resonance-photon-dark-tranche/REPORT.md)
records 96 passing regression tests and 1,896 saved native XML derivative
comparisons. Photon selection bypasses and dark-electron pole/negative-interval
edge cases were fixed during review. No native calculations or raw physics
kernels were changed. These scoped interfaces do not qualify broader targets,
kinematics, stochastic/cache contexts or full tunes. C12, the four bounded GVLE
profiles and zero globally qualified nominal/full-XML tunes are unchanged.

## MK and dark-sector common interfaces (2026-11-09)

The [free MK interface](COMPILED_RES_MK.md) exposes four density/projection
observables at 15 exact regular profiles, with 29 represented XML coordinates.
The [ordinary dark-DIS interface](COMPILED_DARK_DIS.md) exposes densities
and two retained selected-hit W/Q² bins. Its nominal full-bin selection reports
the Cut21 panel tie; maximal regular subsets remain available.
The [dark-neutrino interface](COMPILED_DARK_NEUTRINO.md) exposes explicitly
shared-mass densities and ordinary finite/full-range integrals with all eight
XML coordinates represented. Literal native Default totals stay separate.

The [combined report](../../audit/continuous-campaign-2026-11-09/mk-dark-tranche/REPORT.md)
records 82 integration tests plus two manifest regressions and 3,874 accepted
saved native XML derivative comparisons. Dark-DIS inactive/tied bin stencils
remain separate diagnostics. No new native calculations or raw-kernel changes
were needed. Nuclear MK, broader domains, owning native totals and full-tune
closure remain open. C12, four bounded GVLE profiles and zero globally qualified
nominal/full-XML tunes are unchanged.

## Checked dark-elastic, Pais and Bardin interfaces (2026-11-09)

The common compiler now binds [free Ahrens dark elastic](COMPILED_DARK_ELASTIC.md),
[stationary Pais strange QE](COMPILED_STRANGE_PAIS.md), and
[Bardin radiative IMD](COMPILED_BARDIN.md). Their bounded evidence includes
2,921 density rows, 12 ordinary integrals and 1,672 native XML derivative
comparisons. The final nine-file integration suite passed 82 tests without
skips. Bardin owns no continuous physics XML; its empty XML operators confer
no kinematic derivative qualification. Positive converged Bardin point values
remain unqualified. A targeted Pais fixed-zero reverse-AD guard preserves the
raw physics and previously completed comparisons.

The [batch report](../../audit/continuous-campaign-2026-11-09/elastic-strange-bardin-tranche/REPORT.md)
records exact scopes, source reviews, provenance and execution receipts. No
new native calls or raw model changes were made. Broader nuclear/integral
profiles, owning native totals and physical tune closure remain open. C12,
four bounded GVLE profiles and zero global nominal/full-XML tunes are unchanged.

## Original headings 1, 15 and 16 closed (10 November 2026)

The [full-heading closure record](HEADING_CLOSURE_1_15_16.md) independently closes the original runtime-inventory, CEvNS, and leptonic/IBD headings. This is 3 of the original 22 headings, with 19 remaining; earlier subproject batches are not counted as completed headings. The inventory accounts for all 86 pinned configurations and 23,102 native cases including helpers. CEvNS covers the full 3,351-ion catalogue and all source-defined branches. Leptonic/IBD includes checked observables, XML operators, native ownership/routing and the repaired Bardin integration decisions.

The final shared regression passed 47 tests, and all three requirement matrices have independent review. Exact ordered Bardin numerical parity is tied to the recorded Darwin arm64 CPU/x64 JAX runtime; guarded and converged profiles remain explicit. C12 and the four bounded GVLE profiles are preserved. Global nominal and full-XML tune qualification remain at zero; other physics, build/asset prerequisites, tune closure and performance obligations retain their original scope.

## Original heading 2 closed (10 November 2026)

The [full XML catalogue](FULL_XML_CATALOGUE.md) has passed independent
review across all 86 configurations, 12,019 factory/helper configurations and
18,950 XML declarations. It records consumer identities, native defaults and
recursive resolution, dynamic coordinates, activity and construction dependencies.
The completed original headings are **1, 2, 15 and 16: 4 of 22**, with 18
remaining. The [current campaign](HEADING_CLOSURE_2_14_18.md) continues
full headings 14 and 18. Catalogue closure does not add numerical physics or
tune qualification; the C12 anchor and four bounded GVLE profiles are unchanged.

## Original headings 2, 14 and 18 closed (10 November 2026)

The [full-heading closure record](HEADING_CLOSURE_2_14_18.md) accepts the
complete XML catalogue, coherent-pion/diffractive coverage, and high-energy
lepton/photon/anomaly-gamma coverage after independent reviews. Coherent
coverage includes RS, BS, finite-mass BS, Alvarez–Ruso and Rein diffraction,
complete physical support, direct source branches, XML operators, native
ownership and routing. The exact public AR adaptive replay passed its unchanged
combined convergence gate; its saved state graph was independently reconstructed.

The [high-energy interfaces](HEADING18_HIGH_ENERGY.md) retain divergent
PhotonRES support explicitly and distinguish physical JAX calculations from the
pinned-platform literal PhotonCOH helper. Final-source migrations reuse saved
native observations; retained failures and source/runtime exclusions remain visible.

The completed original headings are **1, 2, 14, 15, 16 and 18: 6 of 22**, with
**16 remaining**. This counts original headings, not implementation subprojects
or percentage of effort. The C12 anchor, four bounded GVLE profiles and zero
globally qualified nominal/full-XML tunes remain unchanged.
