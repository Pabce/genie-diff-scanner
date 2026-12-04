# Complete inclusive GENIE port: implementation plan

Current original-heading accounting and the user-deferred EvtLib item are in
[Port heading status](PORT_HEADING_STATUS.md). As of 2026-11-15, **7/22** original
headings are accepted; heading 5 is reopened for the native empty-histogram
sampler law, and the full heading 6, 7 and 8 campaign is in progress.

Decision: 2026-10-31. This expands the programme from G21 to **all inclusive
cross-section models and tunes in a versioned GENIE inventory**. This document
records the original plan and inventory; implementation is now tracked in the
[execution report](INCLUSIVE_PORT_EXECUTION.md).
The existing G21 code and its qualified fast path remain the regression anchor.

## 1. Scope and meaning of completion

Port the inclusive physics dependency graph once, then compose tunes from it.
Do not build separate implementations for every tune or perform a single
unreviewable rewrite. Parallel work proceeds by model family, with frequent
integration and independent validation. All families enter the backlog now;
ordering the work does not reduce the completion scope.

The initial reference is the local `genie-dev` checkout at
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, with relevant working-file hashes,
resolved runtime/build features and external assets. The existing `genie-diff-scanner`
baseline is `9b2c480d899dad1e4f33f09862b412df739e2c3d`. Scope is not an unbounded
claim about every historical or future GENIE release. Other releases get explicit
manifest comparisons and compatibility profiles; never silently update the oracle.

The primary scope is electron/positron and neutrino/antineutrino inclusive
scattering, wherever the native model actually supports that probe, current,
target and domain. Include CC, NC and EM; free proton/neutron, nuclei and electron
targets; all lepton flavors with their masses and thresholds. Inventory optional
high-energy and exotic scattering families too: their inclusive kernels are
part of the full-port backlog, not silently dropped from the denominator.

Phase one still means **every XML-configurable physics dependency**, including
optional `GetParamDef` reads, vector/matrix coefficients, service/global reads,
target overrides, and parameters used to produce caches or tables. Model
selectors are discrete configurations. Numerical settings have convergence
contracts, rather than being ordinary fit coordinates. Internal-only knobs and
microscopic parameters absent from GENIE's XML interface remain phase two.
This scope expansion does not authorize invented tensor deformations or hidden
parameter derivatives through fixed tables.

Provide, where defined by each model:

- Native elementary differential densities and total cross sections.
- Inclusive outgoing-lepton distributions after integrating unobserved variables.
- Finite energy/angle bins, flux averages and target mixtures with explicit units.
- Recoil observables for channels such as CEvNS, whose natural observable is not
  an outgoing charged-lepton spectrum.
- Values, selected/full Jacobians, JVP/VJP and fit residuals, with validity and
  derivative-domain information. Large parameter sets need operator products
  without requiring a dense Jacobian at every call.

Free-target elastic kinematics can produce delta-function support in a nominal
two-dimensional lepton spectrum. Represent that measure analytically and through
bin integrals; do not smear it into an invented ordinary point density. A model
with a native total-only API must not acquire a fabricated differential spectrum.

Exclude event records, detector simulation, exclusive hadron sampling, decays,
and final-state transport that cannot affect the requested inclusive observable.
Keep their configuration provenance and an explicit inapplicability reason.
Inclusive AGKY suppression, primary-interaction Pauli/binding effects, coherent
pion distortion and other terms that affect the cross section stay in scope,
regardless of which GENIE directory contains them. CC0pi or other hadron-selected
data are not fully inclusive and are outside this port's observable contract.

## 2. Measured starting inventory

The [planning snapshot](../../audit/full-port-plan-2026-10-31/README.md) contains:

| Static observation | Count | Interpretation |
| --- | ---: | --- |
| Classes descending from `XSecAlgorithmI` | 55 | Includes base classes, dispatchers, placeholders and event-library adapters |
| CMC-style configuration directories | 43 | Filesystem candidates, not 43 distinct physics implementations |
| Nested tune-directory occurrences | 46 | 43 distinct names; one name appears under four directories |
| `XSecModel@...` XML declarations | 861 | Repeated declarations, not independent models or runtime selections |

Header scanning is lexical, not a C++ compiler or runtime audit. The snapshot
retains two unrelated class-short-name collisions and the known flux-fragment
XML parse failure. Full resolution and dynamic-factory closure are package P00.
Nested directory names must not be converted blindly into accepted tune IDs.

Important concrete findings from this checkout:

- `HybridXSecAlgorithm` dispatches between nuclear and free-target kernels;
  importing the nuclear default alone does not implement its tune.
- The Martini MEC class has a zero-returning `XSec` placeholder. Record
  `native_placeholder`, not a successfully ported physical Martini calculation.
- `EvtLibPXSec` reads total-cross-section graphs, while its differential `XSec`
  aborts. Its total-only asset contract is separate from a physics kernel port.
- HEDIS includes structure-function generation and optional APFEL/LHAPDF paths.
  Porting its outer formula alone cannot close its parameter dependencies.
- The current C12 implementation covers only part of SuSAv2, BSKLN/RES, BY/DIS,
  the LocalFGM measure and their shared dependencies. “All 36” remains a local
  capability statement, not full G21 coverage.

The official [tune overview](https://genie-mc.github.io/tunes.html) explains the
sharing of physics constructions across CMCs and FSI variants, but its displayed
inventory is older than this checkout. The [release/dependency page](https://genie-mc.github.io/releases.html)
is background for build profiles. Local source, resolved configuration and
reference receipts determine this port's claims.

## 3. Coverage ledger and tune closure

Use two linked, machine-readable ledgers, not a single percent-complete number.

**Model capability key:** native algorithm/configuration, interaction channel,
probe/current, target or target domain, observable, reference profile and asset
identity. Store implementation module, source dependencies, parameter closure,
support domain, numerical policy, owner/task, blockers and validation receipts.
Track independent states for forward values, derivatives, nuclear fold, native
total, inclusive projection and performance. For example a forward-validated
free-nucleon kernel can still lack nuclear or gradient qualification.

**Parameter identity:** concrete consumer and resolved source layer plus key or
vector element. Store aliases/sharing, units, default, allowed native domain,
source-read location, activity conditions, consumers, derived dependencies and
smoothness. Sharing must follow the actual resolved override semantics; equal
XML names in different consumers are not automatically one coordinate. Optional
defaults omitted from XML must still be inventoried. Preserve the distinction
between compile-time constants and real XML reads that are later ignored.

Candidate states include `unreviewed`, `implemented_unvalidated`, `qualified`,
`inactive_in_profile`, `native_placeholder`, `native_invalid_domain`,
`missing_asset`, `missing_reference_build`, `total_only`, and
`outside_inclusive_scope`. An unavailable reference is a blocker, not a pass.
Every exclusion needs a source-backed reason. Each tune manifest expands its
native interaction list and requires closure over **every requested component**.

Resolve all discovered baseline/tuned configurations and the configured generator
lists. Deduplicate native kernel/configuration cases only after comparing the
inclusive dependency graph, parameter values, assets, cuts and binding/folding
contract. FSI-only variants can share physics evidence if that equivalence is
demonstrated; each still needs an import/dispatch check. Cross-section alternatives
present in the source but absent from default tunes need direct model fixtures.

Completion requires all ledger rows to have a justified disposition, and every
in-scope non-placeholder capability to be qualified over its declared domain.
“Every model file exists” or “every tune XML parses” is not completion. Separate
nominal tune reproduction from full XML-variation coverage and report both.

## 4. Shared architecture

Keep JAX/x64 as the main numerical backend. Extend the existing library in place;
retain `observables/c12.py`, the current fit API and independent W-coordinate
reference as working adapters. Avoid a wholesale migration before new kernels
can use the shared interfaces.

| Layer | Contract |
| --- | --- |
| Configuration import | Offline native resolver exports immutable normalized manifests; standalone runtime consumes manifests without GENIE/ROOT |
| Physics specification | Typed interaction/probe/current/target, discrete choices, continuous parameter PyTree, asset bundle and versioned compatibility profile |
| Kernel | Pure supported-coordinate density, explicit differential measure/units, parameter dependency set and native process checks |
| Nuclear layer | Joint initial-state distributions, binding, boosts, Pauli rules, species weights and conditional normalization appropriate to each model |
| Projection/integration | Transform native coordinates and integrate unobserved variables; moving boundaries, bin/flux integration and delta support |
| Composition | Native dispatch/hybrid/linear combinations, exclusive interaction-channel accounting and joins; fail incomplete totals |
| Differentiation/preparation | Dependency-aware subexpression reuse, exact boundary terms, JVP/VJP, certified fast paths and fresh cache identities |
| Inference | Existing bounds/priors, constraints, profiled amplitudes where valid, GN and local identifiability diagnostics |
| Development oracle | Native GENIE adapters and scanner comparisons with immutable input/output receipts, excluded from production runtime |

Proposed interfaces, to be finalized in P01 before dependent agents implement:

```python
spec = load_model_manifest(path)           # selectors, parameters, assets, reference identity
model = compile_model(spec, observable, numerics, free_parameters)
prediction = model.evaluate(parameters, points)
jvp = model.jvp(parameters, points, direction)
report = model.qualify(parameters, reference_cases)
```

Results carry component values, units/measure, numerical error diagnostics and
separate value/gradient statuses. Structural validation occurs before JIT;
compiled numeric status flags propagate runtime failures. Unsupported input
must never masquerade as a zero cross section or zero derivative.

Do not force every family into the C12 momentum fold or the same native phase
space. Some models already integrate nuclear motion; folding those again is
wrong. A free-neutron algebraic fixture is not a claim about an experimental
free-neutron target. Native total integrators can also have a different approximation
from a scanner projection; expose that difference rather than fitting it away.

Generalize the successful dependency factoring, exact contraction, moving-domain
quadrature and variable projection where their proofs apply. EM-specific
contractions, cached p/W geometry and fixed C12 support certificates are not
automatically valid for weak currents, other nuclei or new free nuclear inputs.

## 5. Work packages and dependency graph

Each implementation package includes source audit, XML mapping, pure kernels,
reference fixtures, gradients and a usable integration path. A reference-only
or forward-only delivery is recorded as partial. These are work packages, not
claims that every named source class currently calculates valid physics.

| ID | Deliverable and native families | Dependencies | Completion evidence |
| --- | --- | --- | --- |
| P00 | Full tune/model/parameter/build/asset inventory; dynamic helpers, globals, optional XML reads and placeholders | Planning snapshot | Reviewed ledger; all candidates accounted for; baseline/overlay resolution receipts |
| P01 | Interaction, parameter, units/measure, status, asset and capability contracts; preserve C12 adapters | P00 initial schema | One free-target and one nuclear adapter use contracts without regression |
| P02 | Generic native oracle and finite-difference runner; separate processes for config-sensitive caches | P00, P01 | Component differential/total/projection fixtures, fresh-load override tests and hash-verified resume |
| P03 | Shared quadrature, interpolation, massive-lepton kinematics, roots/boundaries, portable asset readers | P01; expand with families | Analytic tests plus native interpolation/support and moving-boundary tests |
| P10 | Elastic/axial form factors: dipole, Galster, BBA03/05/07, z expansion, transverse enhancement, running axial mass; LS/MK form-factor providers | P01–03 | Every configured coefficient live; normalization, signs, symmetries and weak/EM limits checked |
| P11 | Free/QE/NC elastic: Rosenbluth, Llewellyn-Smith, Ahrens, Smith-Moniz, Nieves; hybrid routing | P10, P12 as required | EM/CC/NC, nu/antinu and mass thresholds; native values, integrals and XML gradients |
| P12 | Target/general nuclear infrastructure: FGMBodekRitchie, LocalFGM including SRC, SpectralFunc/1d, EffectiveSF, NuclearModelMap; binding/density services | P01–03 | Native normalized measures and joint p/removal-energy correlations; appropriate folds and all moving-input derivatives |
| P13 | SuSAv2 QE/MEC, Nieves MEC, empirical MEC; target scaling, Q-value shifts, optional MEC weights and blend choices | P01–03, P12 when applicable | Native tensor contractions, pair/species accounting, target scaling, interpolation/support and external-parameter gradients |
| P14 | RES/SPP: Rein-Sehgal, BSKLN Berger-Sehgal/KLN, P33, MK, MAID, Bosted-Christy | P01–03, P10/12/15 where needed | Amplitudes/interference and resonance sums, weak terms, native channel definitions, joins and inclusive projections |
| P15 | DIS: QPM/BY, PDF backends, KNO/AGKY inclusive dependencies, charm subtraction and nuclear factors; HEDIS/QCD subpackage | P01–03, P12 when applicable | Flavor/current signs, massive-lepton terms, interpolation, active cache-generation parameters and moving joins |
| P16 | Coherent/diffractive: RS, BS and finite-mass BS, Alvarez-Ruso, Rein diffraction, Patton CEvNS | P01–03, target services | Required hadronic/angular integrals, distortion/form factors, recoil spectra and boundary derivatives |
| P17 | Other SM channels: neutrino-electron, IMD/annihilation/radiative model, IBD/oxygen and IBD map, charm, strange kaon/hyperon, anomaly gamma, HE lepton/Glashow/photon families | P01–03, P10/15 per model | Native totals and available inclusive distributions, channel overlap checks, mass thresholds and all active XML controls |
| P18 | Optional exotic scattering: boosted-DM elastic/DIS/electron and dark-neutrino coherent; total-only event-library assets; placeholder dispositions | P01–03, P10/15/16 per model | Separate probe/model domains; no invented scattering content for decay/HNL/NNbar dummy classes |
| P19 | All-tune composition and generalized inclusive observables; per-family performance and fit smoke tests | Incremental P10–18 | Full component closure for each declared tune/profile; nominal and perturbed validation, standalone execution |

`NormXSec`, `XSecLinearCombinations`, `HybridXSecAlgorithm` and `IBDXSecMap`
belong to composition, not separate physics theories. Treat inclusive Bosted-
Christy and exclusive SPP/RES models as alternatives according to native dispatch;
do not sum overlapping descriptions. Keep the local MAID implementation as a
distinct pinned profile and preserve the unrelated `genie-dev` working tree.

Critical paths are P00/P01/P02, then shared nuclear/form-factor infrastructure,
then tune closure. P12 and P13 can run alongside elementary P10/P14/P15 after
contracts stabilize. P16/P17 have independent early kernels and can fill idle
slots while harder dependencies are being resolved. Do not hold all useful
physics work until the entire static catalogue is manually annotated.

## 6. Reference and validation strategy

Extend the existing adapters under `genie-diff-scanner/reference`, linked to the pinned
GENIE build. The scanner is a valuable independent nuclear/EM oracle where it
supports the requested branch; it is not assumed to support every new model.
New inclusive projections require direct native kernel integration or a small
development-only adapter in this repo. Neither reference repository is modified.

Run each model/configuration override in an isolated native process when global
singletons, table caches or `LoadConfig` mutations can contaminate the result.
Record actual loaded libraries, active XML precedence, asset hashes, native
interaction bits and configuration/parameter values. A source checkout hash
alone does not identify a loaded library. Instantiate concrete algorithms and
enumerate interactions; the existing configuration-only exporter is insufficient.

Qualification ladder for each capability:

1. **Configuration:** selectors/defaults/overrides and actual reads match, including
   consumer-specific aliases and optional parameters. Wrong/unknown controls fail.
2. **Elementary values:** native interior points, boundaries, thresholds, zeros,
   relevant probe signs/flavors, targets and distinct discrete branches. No totals
   that hide opposite component errors.
3. **Measures/integrals:** native nuclear probabilities, binding, normalization,
   support and inclusive projection; independent quadrature refinement and native
   total comparison where definitions agree. Delta terms treated analytically.
4. **Derivatives:** every active XML coordinate at nominal and interior perturbed
   points; native finite differences over multiple steps, feasible one-sided
   checks at bounds, JVP/VJP consistency, normalized-measure and moving-boundary
   identities. Separate undefined derivatives from physical zeros.
5. **Composition:** native interaction lists and no missing/double-counted channels;
   full tune/target observable agreement and perturbations across shared consumers.
6. **Standalone/performance:** runtime works without GENIE/ROOT; cold compile,
   preparation, warm value/Jacobian/JVP/VJP, memory and refinement costs measured
   separately. Reuse exact subgraphs only with closed dependency identities.
7. **Fitting:** bounded synthetic closure in identifiable combinations, then
   existing C12 regression. More experimental fits are not part of the weekend
   port's acceptance criteria and do not replace native validation.

Use a coverage-driven test matrix: representative H/free nucleons, C12, O16,
Ar40, Fe56 and a heavy nucleus as applicable, plus every special-case target
branch, light nuclei and thresholds. Cover electron/muon/tau mass regimes,
low-Q2/joins/resonances/DIS/high energy only where supported. Test every distinct
algorithm/branch and XML dependency at least once; then add pairwise configuration
combinations and seeded domain samples. A small representative matrix does not
certify arbitrary targets or energy extrapolation: declare qualification domains.

Set absolute/relative value and scaled-gradient budgets per family **before**
promotion, based on native precision and intended observables. No blanket
percentage can qualify all models near zeros. Retain the existing C12 gates:
0.02 data-error units for component/column refinement, 5% whole-objective-gradient
agreement, and 0.002 error units for established self-FD/directional checks.
These data-scaled gates are not universal tolerances for unrelated channels.

## 7. Native compatibility and hard dependencies

- Preserve the current profile-specific KNO compatibility bound and arithmetic
  checks. Do not impose its numerical Wcut bound blindly on unrelated models.
  New native failures produce explicit safe-domain restrictions or blocked
  capabilities; do not fix GENIE or select a physically nicer formula silently.
- Do not optimize through switches, spline topology jumps, native histogram bin
  count changes or PDF-member choices as though they were smooth scalars.
  Provide branch-aware evaluation and derivatives where defined. Discrete scans
  and one-sided boundary derivatives are different APIs from continuous fitting.
- Fixed response/PDF assets are valid phase-one implementations only for the
  parameters they actually expose. If XML controls change an asset's construction
  (not merely its lookup), implement that dependency or mark it unsupported.
  HEDIS/APFEL coefficient generation is a critical-path risk, not a free shortcut
  through saved tables. A foreign callback or finite-difference wrapper is not
  the production differentiable implementation.
- Missing/partial tables require explicit policies and identities. Do not
  generalize the existing hash-specific SuSAv2 zero-tail policy to new files.
- Inspect provenance/attribution and asset redistribution terms before copying
  upstream implementations/data. The port can load locally supplied assets and
  store hashes/recipes without bundling them. This is implementation provenance,
  not a claim that public source implies unrestricted redistribution.
- Preserve physics that lives outside the obvious XSec class: interaction-list
  generation, direct factory calls, nuclear density services, lepton masses,
  PDF evolution and conditional normalization can determine the result.

## 8. Weekend execution and handoff

Use the [ready-to-paste handoff](WEEKEND_PORT_HANDOFF.md). The user subsequently
authorized launching the Ultra thread with expanded subagent delegation. There
is no project-imposed three-subagent cap: one integrator coordinates as many
agents as the runtime supports and independent ready packages justify, including
additional validation/review agents. Respect enforced tool limits; use successive
waves when capacity is lower. The three-lane schedule below is an illustrative
minimum layout, not a cap on concurrency.
Use isolated worktrees/file ownership, stable small contracts and family-scoped
commits. Integrate a native-validated vertical slice early, then repeat.

Suggested dispatch order:

| Wave | Integrator | Agent A | Agent B | Agent C |
| --- | --- | --- | --- | --- |
| A | P00 ledger + P01 contracts; retain regression snapshot | P02 oracle | P10 form factors/free kernels | P12 nuclear audit + reusable measure contracts |
| B | Composition and review/validation | P13 tensors/external controls | P11 QE/weak elastic | P14 RES extension |
| C | Tune closure, failure triage, performance | P15 DIS/charm/HEDIS | P16 coherent/diffractive | P17 leptonic/IBD/rare channels |
| D | Remaining coverage and integration | Highest remaining dependency | P18 optional families/assets | Independent review of promoted families |

Waves are dependency-based dispatch suggestions, not promises that each takes a
fixed number of hours. A blocked agent should switch to another ready package
and leave a precise blocker, rather than fabricate support or stall the programme.
Independent review means checking the native formula/config/measure, not merely
re-running the implementation's own tests.

Keep local execution. Do not multiply six-worker benchmarks by three agents.
The integrator owns a resource lock for heavy JAX/native validation; lightweight
source work can continue in parallel. Start bounded pilots, cap caches/memory,
and preserve laptop-friendly resource use. Report progress every 15–60 seconds
for costly jobs; atomic checkpoints include source/config/asset identity and
resume only verified completed units. Use fresh output directories. Run long
campaigns as durable workers with progress/checkpoints if the host permits;
chat activity alone is not a reliable job supervisor.

After each integrated package, record task/commit, native cases and parameters
qualified, remaining domain gaps, artifacts, tests and timing. A short handoff
state names the next executable task. Do not repeatedly run the entire expensive
suite after documentation edits; run targeted scientific checks per package,
then the full regression at integration milestones.

**Weekend target:** establish exhaustive accounting and reusable reference/API
infrastructure, then qualify as many complete model families as possible. A
credible stretch goal is broad common-tune coverage plus a precise residual
backlog. Completion of every advanced kernel and external dependency in one
weekend is not a defensible promise. Work continues toward full scope; the
report must distinguish qualified capabilities from code written and blockers.

## 9. First executable tasks in the new thread

1. Verify branch/worktree state and this inventory against current source. Lock
   source/runtime identities; retain all existing G21 artifacts and constraints.
2. Create the linked capability/parameter/tune ledger and task queue from the
   snapshot. Resolve duplicate tune-directory names and placeholder dispositions.
3. Finalize small P01 contracts and the generic oracle request/receipt format.
   Include explicit total-only and distribution-valued capabilities from day one.
4. Launch ready Wave A agents with exclusive ownership; split independent audits,
   reference cases and reviews into additional agents as capacity permits. Root
   handles shared interfaces, integration, resource scheduling and independent review.
5. Deliver one new end-to-end free-target EM/weak case and one generalized nuclear
   case before broad formula transcription. Reuse their receipts for later tune
   composition. Preserve the C12 prediction/Jacobian baseline.
6. Dispatch remaining ready packages continuously; update ledgers and resume
   state. Stop only for actual external blockers, task limits or user instruction;
   do not declare full completion from a passing partial suite.

No new physics implementation or expensive validation run is claimed by this
planning document. See the snapshot for the actual bounded checks performed.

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
