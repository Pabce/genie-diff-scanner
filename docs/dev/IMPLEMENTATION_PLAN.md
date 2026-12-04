# Implementation plan

**2026-11-15 correction and campaign:** [Heading 5 is reopened](PORT_HEADING_STATUS.md) after a native LocalFGM empty-histogram sampler counterexample. **7/22 original headings remain accepted.** Its sealed nonempty-histogram results remain valid in their documented domains. Full headings 6, 7 and 8 are in progress; heading 3 remains deferred for a real EvtLib asset. No new whole-tune qualification is claimed.

The in-progress [general NewQEL interface](NUCLEAR_GENERAL_QEL_PORT.md) distinguishes the conditional-success state law from explicit finite spectral histories. The newly identified SF2D retry exhaustion and unprovided-target zero reset are implemented and under qualification. It also preserves the accepted LocalFGM empty-histogram atom. The Pauli-CDF reduction, optional EffectiveSF component quadrature and resumable public operator execution remain under qualification. Complete source measures, support checks and separate value/derivative gates are retained.

**2026-11-02 GVLE flavor update:** [Four bounded free-H total profiles](TUNE_GVLE_FLAVORS_PORT.md) are accepted at 5, 20 and 80 MeV (+12, -12, +14, +16). The -14/-16 Default lists contain an IBD channel rejected by their selected native model; those inclusive totals remain unsupported. Full tune qualification remains open.

**2026-11-01 reviewed campaign update:** [Six bounded component profiles](REVIEWED_CAMPAIGNS_2026_11_01.md) have passed saved-evidence review. Complete tune qualification remains open; the C12 36-control regression and its gates are unchanged. The resumed tranche uses at most two Sol/Luna subagents.

The [execution report](INCLUSIVE_PORT_EXECUTION.md) tracks implementation against
the full-port plan, with separate native-value, XML-gradient and tune states.
[Common model/operator adapters](COMPILED_MODELS.md) are now implemented for
initial standalone families; remaining family adapters and native tune closure
continue incrementally.

**Programme update, 2026-10-31:** [FULL_GENIE_PORT_PLAN.md](FULL_GENIE_PORT_PLAN.md)
is the governing plan for expansion to all inclusive models/tunes in the pinned
GENIE inventory. The sections below retain the original G21 milestones and
their historical evidence. The phase-one XML boundary and existing numerical
contracts remain; this planning change does not promote any additional physics.

## Objective and completion levels

Build an independently executable differentiable inclusive-cross-section
framework. The first complete application is G21 electron scattering. The
student's eight-parameter problem provided the first optimization benchmark;
current priority is XML-configurable parameter coverage, without requiring
reproduction of her optimum. Internal-only parameters are phase two. The model
architecture retains all continuous parameters.

Track three distinct completion levels:

1. **First fit:** all four G21 nuclear EM contributions in the benchmark domain,
   all eight requested derivatives, verified fit and no GENIE production runtime.
2. **G21 XML-parameter coverage:** all XML-configurable continuous inputs of the
   implemented G21 models, including dependencies outside the initial eight, have reviewed
   capability and validation records. All targets/branches claimed as supported
   have tests; no silent fallback.
3. **Underlying-physics coverage:** parameters internal to response/PDF
   construction have a parameterized differentiable implementation, or an
   explicit unresolved status. Fixed tensor tables do not meet this criterion.

Level 3 is explicitly deferred to phase two. It is a substantial physics implementation effort,
not something obtained by wrapping table interpolation in autodiff. Additional
tunes/models extend the same interface and receive their own coverage ledger.
Weak-channel candidates found in source are catalogued without claiming a
validated neutrino implementation.

The 2026-10-30 [XML catalogue milestone](XML_PARAMETER_CATALOGUE.md) implements
generic extraction using GENIE's configuration resolver, a reviewed 36-control
G21 EM C12 fit ledger, canonical fit specifications and dependency-aware strategy
selection. Remaining XML controls are unreviewed/unsupported, not implicitly
covered. New AGKY controls stay live in the exact spline path; other supported
selections retain the general differentiated fold.

## Proposed architecture

The `genie_diff_scanner` Python/JAX package contains the moving-boundary numerical
prototype, C12 SuSAv2 electron QE/MEC components and elementary EM RES/DIS. JAX/jaxlib 0.12.0.1 with CPU/x64 is tested and pinned in `uv.lock`.
The module table describes the intended full architecture. Audited C12 QE/MEC,
elementary RES/DIS, and the C12 RES/DIS nuclear layer are implemented, along
with a four-component point interface. Complete experimental bins remain open.

| Module | Responsibility |
| --- | --- |
| parameters | Canonical parameter identities, aliases, units, bounds, shared dependencies and capabilities |
| models | QE/MEC responses, resonance amplitudes, DIS/PDF/multiplicity formulas; pure parameterized kernels |
| nuclear | Target data, distributions, binding, boosts and nuclear scaling |
| numerics | Interpolation, boundary/root handling, quadrature, derivative rules and convergence diagnostics |
| observables | Point densities, bin/solid-angle averages, acceptance and optional experimental response |
| inference | Residuals, covariance, nuisance parameters, priors, bounded fitting and sensitivity diagnostics |
| reference | Development-only GENIE/scanner adapters, receipts and component/derivative comparisons |
| assets | Portable response/PDF readers, data manifests, conventions and dependency declarations |

Conceptual interface, not implemented API:

```python
prediction = predict(model_spec, physics_parameters, observable, numerical_settings)
fit_result = fit(model_spec, physics_parameters, fit_spec, dataset)
```

The fit specification names free parameters and priors; it never changes the
kernel's parameter interface. Shared parameters are stored once. Each model
reports which parameter dependencies it implements and which inputs are inactive
for a selected branch/observable. Unsupported requests fail before compilation.

Parameter records must distinguish: continuous physics, external model data,
discrete selector, numerical control, and experimental nuisance. Record units,
domain, origin, aliases and derivative validation status. Fundamental constants
may be fixed by policy in a fit while remaining explicit model inputs. Target
identity is discrete; its continuous density/removal-energy data are separate.

Do not let model objects, external callbacks, integer conversion or precomputed
arrays disconnect a differentiable input. A data asset must declare parameters
that are embedded/fixed inside it. Such a dependency cannot be varied through
that asset provider until implemented. Any new tensor deformation is a new
model parameterization, not a recovered microscopic derivative.

## Milestones and acceptance gates

| ID | Deliverable | Exit gate |
| --- | --- | --- |
| M0 | Separate repo, bounded static audit, reproducible evidence and plan | Complete in this initial task; runtime closure remains explicitly open |
| M1 | Runtime configuration/interaction export; full parameter catalogue; benchmark contract | All eight overrides reach the intended consumers; active cuts, assets and component list recorded; unresolved families listed |
| M2 | Differentiable kinematics, interpolation and moving-domain prototype | Independent analytic and numerical derivative checks, including Wcut-like boundary motion; explicit domain/status handling |
| M3 | SuSAv2 QE/MEC nuclear predictions and free-QE branch inventory | Table conventions/support, target scaling, species accounting, shifts and available parameters match reference; hidden tensor inputs flagged |
| M4 | RES and DIS elementary kernels, joining and nuclear folds | Components agree across parameter variations; Wcut and nuclear derivatives converge; no frozen normalization or suppression cache |
| M5 | Complete first fit and broader exposed-parameter tests | Validated numerical benchmark within declared budgets; synthetic closure and held-out checks; gradients outside the original eight verified |
| M6 | Parameterized underlying response calculations and remaining G21 branches | Table-internal dependencies implemented/validated; exposed and internal coverage ledgers closed for the declared model/domain |

M2 includes a small RES/DIS joining problem early to expose the hardest numerical
issue. M3 and M4 share M2's contracts; they are not independent choices of units
or quadrature conventions. Milestones are evidence gates rather than speculative
calendar estimates. Measure effort after M1/M2.

### Current gate status (2026-10-29)

M1's provisional runtime export and all eight override-response checks are
complete. The export retains 311 distinct registry keys with typed occurrences
and source-read candidates; the full reviewed capability catalogue, student
contract and folded reference matrix remain open. M2's analytic single-boundary
and normalization prototype passes 20 tests; physical kinematics, native tensor
interpolation and implicit/multiple-root support remain open. See
[the runtime and derivative report](RUNTIME_AND_BOUNDARIES.md) for evidence.
Neither M1 nor M2 is declared complete as a whole.

Subsequently, M3's C12 QE slice was implemented and checked against native GENIE
at 280 points and three finite bins, including parameter and cut-boundary
derivatives. M2 now includes native bilinear tensor interpolation and explicit
C12 support integration with status/refinement checks. The 38-test suite and
native receipts are documented in [QE_C12.md](QE_C12.md). The fixed assets need
an explicit known-file tail compatibility policy. MEC, other targets, optional
shifters, implicit RES/DIS support and tensor-internal parameterization remain open.

M3's C12 MEC slice is now implemented as well: a single inclusive channel, no
QE multiplicity factors, and the native -2*Eb_C12 EM shift. Its removal-energy
point/bin derivatives are checked against GENIE; this adds an effective shape
parameter outside the initial eight. Analytic outer support/interpolation
intersections fix a derivative-convergence issue missed by values alone. The
shared implementation passes QE regression; [MEC_C12.md](MEC_C12.md) records 46
tests and separate component audits. M3 remains open for other targets, optional
models and the complete branch inventory.

M4's elementary RES/DIS kernels and shared Wcut integration are now implemented.
[RES_DIS.md](RES_DIS.md) records 468 native kinematic points, 33 native control
checks at two steps, and derivative/refinement checks for all 76 explicit inputs.
The active PDF interpolator is ROOT triangular, not the alternative GSL branch.
Native PDF-Q2min=.8 is a genuine nonsmooth parameter point; selected-fit
Jacobians hold it fixed, while full-input tests use .9. BW normalization is
recomputed, with independent adaptive native-BW checks for width-limit controls.
That elementary milestone had 57 tests. The subsequent
[C12 nuclear continuation](NUCLEAR_RES_DIS.md) implements motion, remnant-mass
binding, boosts, phase-space vetoes and nuclear DIS modification. The active
scanner path has no extra conditional accepted-state normalization. Its cached
and direct DIS join modes are now explicit and independently checked; all
97 nuclear inelastic inputs remain connected. After separate component gates,
the four-component C12 point interface exposes 100 inputs and the initial eight
fit derivatives. M4 remains open for other nuclear branches/targets and M5 for
complete experimental bins, student acceptance and fitting. M6 remains the
microscopic tensor/PDF implementation obligation.

### M1: reference and catalogue work

The reference-export tool is owned by this repository and linked against the
existing GENIE build. No GENIE/scanner edits or event production were needed.
Continue the catalogue and reference-matrix work below from its recorded profile.

1. Resolve G21_11a_00_000 / EM provisionally, then the student's exact profile
   when supplied. Export final registries, algorithm graph, source paths,
   enabled interactions and observable conventions. Capture overrides and
   XML search order. Include direct AlgFactory and generated-key dependencies.
2. Confirm the eight canonical aliases and shared identities. Distinguish
   values read by a branch from their actual effect on the EM observable.
3. Record tensor/PDF/particle-data input identities and cut application. Verify
   QE p/n and MEC inclusive component multiplicities.
4. Review candidate parameter families, hard-coded constants and native-table
   embedded inputs. Classify downstream-only knobs separately.
5. Freeze a small reference matrix of components at nominal and perturbed
   parameters, with absolute and relative numerical budgets tied to the
   observable scale. Include low-W and threshold cases and an independent
   simple free-nucleon control.

Student data are required for the final fit contract but not for initial
reference-kernel tests. The [benchmark seed](../../config/g21-fit-benchmark.json)
records supplied names/nominals and leaves unspecified inputs null. It is not
an executable fit configuration or a set of priors.

### M2: numerical design decisions to settle early

- Use invariant kinematics and explicit coordinate Jacobians; preserve finite
  masses where the reference does. Keep exact units at every boundary.
- Start from native bilinear tensor interpolation and actual support. Do not
  introduce smooth splines merely to make derivatives prettier. Derivatives
  can be piecewise and undefined at knots.
- Represent parameter-dependent integration domains explicitly. Map smooth
  allowed intervals onto fixed reference nodes, retaining endpoint/Jacobian
  dependence. Moving cuts include boundary contributions.
- For implicit roots, use differentiable analytic formulas or validated
  implicit derivative rules; track multiple roots and topology changes.
- A fixed reference-node set is acceptable only after support is resolved;
  autodiff through a hard mask over fixed physical nodes can miss flux across
  a moving boundary. Fixed-seed sampling alone does not solve this problem.
- Keep native histogram/discrete prescriptions explicit. If exact compatibility
  is nonsmooth, report that; a continuous replacement requires its own model
  version and physics validation.
- Differentiation of converged integrals is the target. Adaptive mesh decisions
  and cache spline artifacts are numerical issues to inspect separately.
- Prove the derivative of both forward predictions and state/channel
  normalization. Recompute parameter-dependent table values in the graph.

### M3/M4: component implementation order

For SuSAv2, first implement table parsing/interpolation and tensor contraction,
then target mapping/shifts/scaling and channel bookkeeping. Use native model
input grids; this is not a scanner-output emulator. Record tensor-internal
parameter limitations and start locating the underlying response calculation
during M1 rather than deferring discovery until M6.

For RES, port FKR/vector expressions and EM helicity amplitudes, then resonance
line shapes, sums, kinematic support and nuclear integration. Audit integrals
and normalization settings rather than assuming a differential formula suffices.

For DIS, implement GRV interpolation, BY corrections/structure functions and
the cross-section kernel; then normalized multiplicity probabilities and the
low-W join. Include direct-versus-cached native comparisons. Couple RES and
DIS through one Wcut parameter and one explicit boundary policy.

For nuclear variation, retain the actual G21 LocalFGM/FermiMover prescription
and scanner measure first. Support broader nuclear models with explicit
capabilities rather than silently approximating them with this one.

### M5: fitting and performance

Use an explicitly recorded objective for each fit; reproducing the student's
optimum is no longer required. Distinguish
experimental covariance and nuisance parameters from numerical integration
error. Prefer bounded least-squares/trust-region fitting for this initial
residual problem; compare full residual forward-mode Jacobians with scalar-loss
reverse mode on measured workloads. Inspect rank/degeneracy and profile intervals
before interpreting a local covariance as an uncertainty result.

Benchmark startup/JIT compilation separately from repeated evaluations and
gradients. Report end-to-end fit time, memory, accuracy and data size on the
actual machine. CPU/x64 is the reference baseline; accelerator benefit is a
measurement, not an assumed deliverable. Checkpoint fits and log meaningful
progress before running expensive comparisons.

## Risks with concrete resolution work

| Risk | Resolution |
| --- | --- |
| Student setup differs from local G21 | M1 resolved manifest and override propagation test |
| Hidden parameter dependence in response grids | Asset dependency declaration plus M6 underlying calculation; never fake gradients |
| Wcut/histogram topology produces misleading autodiff | M2 moving-boundary tests and explicit nonsmooth capability status |
| Shared parameter or cache is accidentally frozen | Parameter perturbations across all dependent components and cache-free reference checks |
| Forward agreement hides wrong derivatives | Directional checks and gradient quadrature convergence before fitting |
| Numerical errors are absorbed by fit parameters | Tightened-reference refit and likelihood-weighted discrepancy budget |
| Unbounded scope | Named model/domain coverage ledger; milestones preserve full scope while making partial capability explicit |

Official JAX references for implementation: [autodiff](https://docs.jax.dev/en/latest/301/cookbook.html),
[custom derivatives](https://docs.jax.dev/en/latest/301/custom-jvp-vjp.html),
[x64 configuration](https://docs.jax.dev/en/latest/101/default_dtypes.html).
Verify current supported versions when creating the environment.

## M5 first diagnostic implementation

[FAST_C12_FIT.md](FAST_C12_FIT.md) implements a bounded, checkpointed four-spectrum diagnostic with exact algebraic preparation, scalar-loss AD, periodic value/gradient refinement and singular-value reporting. Broader parameter subsets continue through the general model. Synthetic closure, bin/covariance matching and an acceptance-grade student reproduction remain open.

## Current priority: full G21 parameter coverage (2026-10-30)

[ALL_G21_PARAMETERS.md](ALL_G21_PARAMETERS.md) defines the next milestone.
Generic fit specifications and dependency-aware preparation are implemented;
phase one focuses on XML controls and defers internal tensor-response work.
[MOVING_WCUT_FIT.md](MOVING_WCUT_FIT.md) removes the earlier fit's Wcut
restriction and validates boundary derivatives and native branch handling.
[GENIE_COMPATIBLE_FIT.md](GENIE_COMPATIBLE_FIT.md) now excludes the native KNO
overflow domain with coupled implementation constraints; its fresh endpoint
passes native checks. Extend validated XML selections with corresponding native
validity domains and address the residual DIS/NRB degeneracy. Broader kinematics
and target coverage follow sensitivity and validation needs.

## Same-data full XML functionality experiment

[ALL_XML_FIT.md](ALL_XML_FIT.md) describes the live quadrature driver for all
36 currently supported XML controls. It keeps the four-spectrum dataset fixed,
checks values and all selected derivatives under refinement, and records native
KNO/scanner validation separately. Dataset expansion follows this functionality
experiment; weak directions in four spectra are not resolved by selecting more
parameters.

The [live-path optimization](ALL_XML_OPTIMIZATION.md) is now validated on the
same ten-step experiment: 6.43x lower median step time, with all 36 controls,
native constraints, derivative checks and endpoint component validation intact.
Broader datasets can use this path with the existing mandatory refinement
gates; the four-spectrum result remains a functionality test.

[NEXT_OPTIMIZATIONS.md](NEXT_OPTIMIZATIONS.md) records the next-round plan and
a fresh profile of the optimized code. It prioritizes fused geometry gradients,
angular algebra, cumulative RES integrals and DIS integration reordering, with
accelerator/custom-kernel experiments and common value/gradient accuracy gates.

The [local implementation](LOCAL_STRUCTURAL_OPTIMIZATION.md) now provides the
fused pullback, angular moments, qualified RES primitive representation, optional
adaptive rules, experimental x-ordered DIS and projected damped Gauss-Newton.
The user authorized local CPU work and excluded accelerator/custom-kernel work.
Reordered DIS is not promoted because the qualified prototype loses on runtime.
The direct fold remains the independent refinement reference. The preparation
cost is measured separately, and optimizer comparisons use a common objective
target rather than equating different amounts of progress per step.

## Completed direct/optimizer continuation

[DIRECT_OPTIMIZER_ROUND2.md](DIRECT_OPTIMIZER_ROUND2.md) records the five local
investigations and their measured selection. Prefer direct W-outer RES and
profiled adaptive GN for this benchmark; retain all 36 fitted controls, full
physical Jacobians, native guards and independent component/gradient refinement.
Scalar DIS is the recommended execution mode: full-workload batching adds only
3.3%, while exact PDF slicing and panel selection do not improve runtime.
Adaptive stepping without profiling does not beat the fixed-radius endpoint
within the ten-step budget. New modes are explicit options, preserving earlier
comparisons and prepared RES compatibility. Broader data/target coverage still
requires the existing numerical and native validation gates.

## Longer fit and native-domain follow-up

[LONG_GAUSS_NEWTON.md](LONG_GAUSS_NEWTON.md) records the 100-step same-data
extension: chi2=528.8371, conditional local chi2/dof=2.403805, all 36 controls
fitted. Stronger quadrature was needed along the path; source-matched numerical
restarts requalify at saved parameters without importing old caches. The final
stage remains budget-limited and improving.

The native uninitialized AGKY legacy-cap flag adds a conservative
Wcut <= 2.335267203 GeV compatibility restriction. GENIE stays unchanged; the
higher-Wcut trial is explicitly unpromoted. A fresh physical-vector restart
under this restriction passes endpoint gradients, stronger full-data refinement,
five native KNO checkpoints and sampled scanner comparisons. Future same-data
extensions must retain this restriction and the original refinement gates;
broader data/target claims still need their own qualification. The audit includes
both failed checks and the accepted continuation, not just the best scalar loss.

## Further exact evaluation optimization

[PERFORMANCE_ROUND3.md](PERFORMANCE_ROUND3.md) retains all 36 controls and the
native constraints while reducing redundant DIS boundary sorting and native
interpolation arithmetic. The full late-fit AD benchmark improves from 6.75 s
to 5.61 s at three workers and 5.05 s at six. Six workers are recommended only
for this measured local workload. Broader datasets and tunes still require
their own quadrature, gradient and native checks; no accuracy gate is relaxed.

## Reordered direct DIS integration

[DIS_X_FUSED.md](DIS_X_FUSED.md) adds a single compiled point/species reverse
pass with structure-function reuse and logarithmic integration inside the native
momentum bins. The selected mode uses full discrete AD and remains an explicit
`--dis-x-rules` choice. Scalar and batched p-outer integration also skip only
provably zero support panels. [The matched trial](PERFORMANCE_ROUND4.md) keeps
the optimizer, full XML subset and native guards unchanged; the continuous
derivative experiment is retained separately with its failed self checks.

## Algebraic DIS contraction

[DIS_X_CONTRACTION.md](DIS_X_CONTRACTION.md) keeps the selected x-outer numerical
rule and simplifies the density before AD, retaining finite electron mass and
native positivity. [PERFORMANCE_ROUND5.md](PERFORMANCE_ROUND5.md) separates the
fresh paired timing, identical-rule all-column equivalence and independent
numerical/native qualification. The endpoint-sharing experiment is retained
with an explicit default-off switch; its host overhead prevented promotion.

General QPM/BY structure functions and direct QPM/Aivazis densities are
independently reviewed; see [DIS densities](GENERAL_DIS_CROSS_SECTIONS.md).
All represented XML controls, PDF aliases, off-shell masses and standalone
execution have bounded evidence. [Two CC finite bins](GENERAL_DIS_INTEGRALS.md)
also pass native-node, derivative and refinement checks. Broader full-support profiles, nuclear folds and tune closure remain active work. The original
C12 implementation and its 36 controls are unchanged.

The latest bounded additions include [live nuclear histogram quadrature](NUCLEAR_HISTOGRAM_QUADRATURE.md),
[empirical MEC shape](EMPIRICAL_MEC_PORT.md), and MK angular/massless-current
profiles in the [weak resonance report](WEAK_RES_PORT.md). Fixed-radius nuclear
folds, empirical rate closure, MK full integrals and general DIS/AGKY/KNO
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

### Four-campaign checkpoint, 9 November 2026

The [nuclear QE derivative campaigns](NUCLEAR_QEL_FF_ANCHOR.md) now include complete 42-coordinate momentum (B), angular (D) and radial (C64) refinements for the retained C12 fixture. All three individual gates pass. The [SRC/cutoff anchor](NUCLEAR_QEL_BOUNDED_CONTROLS.md) is complete at its base rule. Joint finest-rule convergence, generic nuclear-control refinements, native fullfold derivatives and full tunes remain open. The [four-campaign checkpoint](../../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/REPORT.md) is complete. The subsequent [single p64 removal diagnostic](../../audit/continuous-campaign-2026-11-02/radial-M1-qphi-p64-execution-review/REPORT.md) also completed: the scaled momentum derivative gap remains 7.55986e-6 against a 1e-7 gate after q/phi refinement. The subsequent [response attribution](../../audit/continuous-campaign-2026-11-02/radial-removal-attribution-review/REPORT.md) completed in 135.6 active seconds and localized the gap to explicit removal response below the fixed q0/Pauli join; the larger upper node/weight changes cancel. The subsequent [support-aligned tranche](../../audit/continuous-campaign-2026-11-09/removal-support-tranche/REPORT.md) identifies that feature and passes all 24 cases: dense/nearby momentum refinement and dense two-step removal/radius finite differences. The dense scaled removal gap falls to 1.97e-12. The opt-in split preserves default behavior; full radial/native derivative and tune qualification remain open.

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
