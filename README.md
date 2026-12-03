# diff-xsec

**2026-11-15 correction and campaign:** [Heading 5 is reopened](docs/PORT_HEADING_STATUS.md) after a native LocalFGM empty-histogram sampler counterexample. **7/22 original headings remain accepted.** Its sealed nonempty-histogram results remain valid in their documented domains. Full headings 6, 7 and 8 are in progress; heading 3 remains deferred for a real EvtLib asset. No new whole-tune qualification is claimed.

The in-progress [general NewQEL interface](docs/NUCLEAR_GENERAL_QEL_PORT.md) distinguishes the conditional-success state law from explicit finite spectral histories. The newly identified SF2D retry exhaustion and unprovided-target zero reset are implemented and under qualification. It also preserves the accepted LocalFGM empty-histogram atom. The Pauli-CDF reduction, optional EffectiveSF component quadrature and resumable public operator execution remain under qualification. Complete source measures, support checks and separate value/derivative gates are retained.

**2026-11-02 GVLE flavor update:** [Four bounded free-H total profiles](docs/TUNE_GVLE_FLAVORS_PORT.md) are accepted at 5, 20 and 80 MeV (+12, -12, +14, +16). The -14/-16 Default lists contain an IBD channel rejected by their selected native model; those inclusive totals remain unsupported. Full tune qualification remains open.

**2026-11-01 reviewed campaign update:** [Six bounded component profiles](docs/REVIEWED_CAMPAIGNS_2026_11_01.md) have passed saved-evidence review. Complete tune qualification remains open; the C12 36-control regression and its gates are unchanged. The resumed tranche uses at most two Sol/Luna subagents.

A standalone differentiable framework for inclusive lepton–nucleus cross
sections, starting with G21 electron scattering and its QE, MEC, RES and DIS
contributions. The numerical backend is JAX with double precision.

**Programme expansion, 2026-10-31:** the implementation programme covers
all inclusive cross-section models/tunes in a pinned GENIE inventory, retaining
the XML-configurable phase-one boundary. See the
[full-port plan](docs/FULL_GENIE_PORT_PLAN.md) and
[weekend implementation handoff](docs/WEEKEND_PORT_HANDOFF.md). The C12 branch
below remains the regression anchor; newly qualified slices and their restricted
domains are recorded in the execution report. Full tune coverage is incomplete.

Implementation has started: [execution state and oracle contracts](docs/INCLUSIVE_PORT_EXECUTION.md).
Inventory and model packages have separate qualification states; a registry
export does not certify a tune. Existing C12 gates remain unchanged.
The [common model interface](docs/COMPILED_MODELS.md) provides values, selected
operators and explicit component sums for the first standalone family adapters.
Run `.venv/bin/python examples/inclusive_models.py` for IBD and H3 examples.

The architecture must expose every continuous parameter of each implemented
model. A fit chooses a subset; that subset must never define the physics API.
Phase one focuses on XML-configurable controls; internal-only and microscopic
tensor/PDF-production inputs are phase two. Discrete model choices and numerical
settings are separate from continuous physics controls. Fixed tensor files can
remain model assets for XML parity; their hidden physics is not differentiable.

**Status, 2026-12-01:** the seven mainstream tune rows (G18_10a, G18_10i,
AR23_20i/G24_20i, G21_11a, G18_02a, G18_01a, GEM21_11a) build every generator
through `diff_xsec.tunes` with gradients: totals pass the four checks
([docs/TUNE_STATUS.md](docs/TUNE_STATUS.md)), and every generator has a lepton
spectrum on free nucleons and C12, O16, Ar40, Fe56
([docs/SPECTRA.md](docs/SPECTRA.md)).

**Status, 2026-12-02:** fit-ready observables ([docs/OBSERVABLES.md](docs/OBSERVABLES.md)):
the Sealock C12 electron points in GENIE's event convention, fitted with 35
controls through the tune interface (chi2 341.1 raw, 353.5 event, against
528.8 for the older 36-control fit); flux-averaged neutrino bins on composite
targets (`diff_xsec.observables.neutrino`), checked against a 1e6-event GENIE
sample on CH (RES, DIS, COH, DFR within the sample's statistics, MEC chi2
67/48; QE 70/48 against a 5e5-event QE sample after GENIE's per-radius QE
event convention, the sampler's bound ruled out, 1 to 3% left in single bins).
The realistic case (48 bins, 36 beam energies) takes 2 min a value and 10 min
for a Jacobian over seven parameters on 15 cores (5 min a value at the fine
rule), down from 16 min a value; the brief's targets are not yet met.
Against MicroBooNE's inclusive numu CC data on argon (PRL 123, 131801; 42
forward-folded bins), G18_10a gives chi2 104.6/42 with the true-momentum
overflow left out, as the paper's 103.9 for the same tune evidently did, and
142.6 with it folded; 7 min a value, 22 min a seven-parameter Jacobian. No fit:
the covariance's 19% normalisation mode puts the chi2 minimum at 0.31 times
the prediction (Peelle's puzzle).

**Status, 2026-10-29:** standalone JAX/x64 **C12 QE+MEC+RES+DIS point spectra**
are implemented. RES/DIS include the native LocalFGM histogram measure,
remnant-mass binding, boosts, support and nuclear DIS correction. The nuclear
inelastic tree exposes 97 inputs; the complete C12 tree exposes 100. Both
values and derivatives are checked before accepting a fit Jacobian.

The default reproduces the scanner's cached DIS join with parameter-dependent
spline construction; direct AGKY joining is a separate explicit mode. Their
bound-nucleon predictions can differ materially. See the nuclear report.

Finite-bin RES/DIS observables, broader target coverage and microscopic tensor/PDF
parameter variation remain open. All 36 currently supported XML controls can be
fitted together; the longer constrained Gauss–Newton diagnostic reaches
chi2=528.837 on the same 250 points, with conditional local chi2/dof=2.4038.
It is still improving at its 100-recorded-step budget. The QE assets require the explicit
known-tail policy; MEC and PDF loading are strict. No GitHub remote is configured.

## Start here

- [Installing on Linux](docs/INSTALL.md): clone (about 20 MB; `audit/` is a
  separate repository, [AUDIT_REPOSITORY.md](docs/AUDIT_REPOSITORY.md)),
  the data bundle (`scripts/make_data_bundle.sh`), Python 3.12 by venv or uv,
  and a smoke check with expected values.

- [Running on lxplus](docs/LXPLUS.md): EOS install, CVMFS Python, the pinned
  GENIE tree through `DIFF_XSEC_GENIE_ROOT`, an XLA compilation cache and an
  HTCondor wrapper. Tune and observable tests pass there; values match the Mac
  to 2e-13.

- [All-model inclusive port plan](docs/FULL_GENIE_PORT_PLAN.md): model inventory,
  shared contracts, parallel work packages, validation gates and tune closure.

- [Direct x-coordinate contraction](docs/PERFORMANCE_ROUND5.md): an algebraic
  simplification at identical quadrature reduces the fresh full-Jacobian
  benchmark from 2.88 to 2.40 seconds and matched descent work by 18.5%, with
  all 36 controls live and unchanged gradient/native compatibility gates.

- [Fused DIS integration](docs/PERFORMANCE_ROUND4.md): a direct x-outer fold,
  logarithmic momentum integration and fully differentiated moving quadrature.
  The local all-36-column benchmark improves from 4.87 to 3.10 seconds at six
  workers; the original gradient and GENIE-compatibility gates remain in place.

- [Further local performance gains](docs/PERFORMANCE_ROUND3.md): exact native
  PDF/join algebra and moving-boundary evaluation reduce the late-fit full
  36-column calculation from 6.75 to 5.05 seconds, with unchanged accuracy rules.

- [Longer Gauss–Newton fit](docs/LONG_GAUSS_NEWTON.md): all 36 controls, a 20.36%
  chi2 reduction beyond the ten-step result, stronger quadrature and independent
  checks. A native uninitialized multiplicity flag requires Wcut <= 2.335267203
  GeV; the higher-Wcut exploration is retained as unpromoted. GENIE is unchanged.

- [Direct calculation and optimizer improvements](docs/DIRECT_OPTIMIZER_ROUND2.md):
  W-outer RES, exact amplitude profiling, adaptive GN and validated restarts.

- [GENIE-compatible fresh descent](docs/GENIE_COMPATIBLE_FIT.md): coupled KNO
  arithmetic constraints, native qualification and a fresh 500-step trial.
  The final native comparisons pass; the unchanged-data fit reaches chi2/N=2.748.

- [Moving-Wcut fitting](docs/MOVING_WCUT_FIT.md): boundary-aware preparation,
  eleven-control gradients in 28--29 ms and a 37-second continuation. Native
  KNO overflow prevents accepting the fitted endpoint as a GENIE tune.

- [Expanded XML descent](docs/XML_DESCENT.md): matched eight/eleven-control
  250-step trials on the same data, gradient checks, timing and active-bound limits.

- [XML catalogue and generic fitting](docs/XML_PARAMETER_CATALOGUE.md):
  tune-independent native extraction, XML provenance, the reviewed 36-control
  G21 C12 subset, generic fit specifications and dependency-based preparation.

- [Nuclear RES/DIS and complete C12](docs/NUCLEAR_RES_DIS.md): scanner comparisons,
  moving boundaries, joining modes, full input scope and remaining limitations.

- [Elementary RES/DIS implementation](docs/RES_DIS.md): shared Wcut, native PDF
  interpolation, parameter scope, normalization and derivative evidence.

- [C12 MEC implementation and validation](docs/MEC_C12.md): inclusive normalization,
  active removal-energy shift, boundary derivatives and QE regression.

- [C12 QE implementation and validation](docs/QE_C12.md): standalone example,
  parameter scope, table defect policy, units and native comparisons.

- [Runtime export and boundary results](docs/RUNTIME_AND_BOUNDARIES.md): commands,
  resolved model graph, cut-source discovery, derivative tests and remaining gates.

- [G21 dependency audit](docs/G21_DEPENDENCY_AUDIT.md): verified source findings,
  parameter families, external data, and unresolved runtime questions.
- [Implementation plan](docs/IMPLEMENTATION_PLAN.md): architecture, milestones,
  acceptance gates and the first executable task.
- [Validation contract](docs/VALIDATION.md): values, derivatives, numerical
  convergence, experimental observables and fitting tests.
- [Project context](docs/PROJECT_CONTEXT.md): agreed scope and handoff state.
- [Evidence snapshot](audit/local-g21-2026-10-29/manifest.json): source identities,
  SHA256 hashes and bounded data-asset inventory.

The first fitting benchmark uses these parameters, supplied by the user:
`DIS-EM-XSecScale`, `NRB-EM-XSecScale`, `RES-EM-XSecScale`, `RES-Mv`,
`RES-Omega`, `Wcut`, `QEL-EM-XSecScale`, `MEC-EM-XSecScale`.
The student's partial best-fit values and quoted percentages are not adopted
as reference results or priors.

## Run the complete C12 point example

```bash
uv sync --locked --extra test
.venv/bin/python examples/c12.py \
  --tensor-dir /path/to/external/tensors \
  --pdf-grid /path/to/GRV98lo_patched.LHgrid \
  --asset-policy g21_verified_zero_tail
```

Add `--jacobian` for the eight initial-fit derivatives. First compilation can
take minutes; subsequent calls reuse compiled kernels. `--join-mode direct`
selects the separately validated uncached contract. Neither prediction path
loads GENIE or ROOT. A failed component produces an unaccepted (`NaN`) total.

## Run the elementary RES/DIS example

```bash
uv sync --locked --extra test
.venv/bin/python examples/res_dis.py --pdf-grid /path/to/GRV98lo_patched.LHgrid
```

This reports p/n W integrals and the six relevant initial-fit derivatives.
The native PDF floor itself has a discontinuity at its nominal value; full
Jacobian requests flag it, while selected fits can keep that floor fixed.
See the report before interpreting elementary results as nuclear observables.

## Run the physical MEC example

```bash
uv sync --locked --extra test
.venv/bin/python examples/mec_c12.py --tensor-dir /path/to/external/tensors
```

This requires only the audited inclusive `SuSAv2_1000060120_MEC_EM.dat` file.
No pn/pp contribution is added to it.

## Run the physical QE example

```bash
uv sync --locked --extra test
.venv/bin/python examples/qe_c12.py \
  --tensor-dir /path/to/external/tensors \
  --asset-policy g21_verified_zero_tail
```

The two named C12 QE tensor files are external inputs, not redistributed here.
Strict loading is the default; the explicit policy accepts only the exact audited
files. See the C12 QE report before using other assets or domains.

## Run the numerical prototype

```bash
uv sync --locked --extra test
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_boundary_prototype.py --output out/boundary-receipt.json
```

The standalone prototype does not load GENIE or ROOT. Enable JAX x64 explicitly
in applications; the example and tests do so. See the runtime report for building
and running the separate development-only GENIE adapter.

## Reproduce the static audit

Only the Python standard library is required for the static audit tool:

```bash
python3 scripts/collect_source_audit.py \
  --genie /Users/pbarham/opt/genie-dev \
  --scanner /Users/pbarham/opt/genie-xsec-scan \
  --output audit/NEW-SNAPSHOT-NAME
```

Pass paths appropriate to the local machine. Existing output directories are
refused. The collector reads the explicit [scope](config/audit-scope.json),
hashes selected files and assets, and records XML declarations and lexical C++
parameter-access candidates. It neither loads GENIE nor resolves its runtime
registries. It does not copy upstream source or response-table payloads.

The scanner remains an independent numerical reference. GENIE and ROOT are
development/reference dependencies; the eventual production library must not
load them. Existing native response/PDF tables may be model inputs with explicit
provenance, which is distinct from fitting an emulator of scanner outputs.
Distribution permissions and upstream attribution must be settled before
redistributing external code or data; no project license has been selected yet.

## Prepared XML fitting

The four-spectrum C12 benchmark has prepared JAX paths, live Wcut derivatives,
data-scaled refinement checks and checkpointed descent. The new
[moving-cut path](docs/MOVING_WCUT_FIT.md) removes the earlier 1.69-GeV example
restriction and retains native nonsmooth branch changes. The original
[fast path](docs/FAST_C12_FIT.md) and [bounded XML trial](docs/XML_DESCENT.md)
remain documented. The general 100-input observable remains the interface for
other parameter subsets.

Within the retained C12 workstream, the next milestone is [full G21 XML parameter coverage](docs/ALL_G21_PARAMETERS.md): extend the implemented generic specifications and dependency-based preparation to broader boundary/target support. Underlying tensor responses are phase two. Exact reproduction of the student's optimum is not required.

The [all-supported-XML functionality fit](docs/ALL_XML_FIT.md) selects all 36
reviewed continuous G21/EM/C12 controls on the same four spectra, using live
parameter-dependent quadrature rather than the eleven-control density cache.

The [optimized live implementation](docs/ALL_XML_OPTIMIZATION.md) keeps all 36
controls and GENIE constraints, reducing the median three-worker step from
70.89 to 11.03 seconds on the M5 Pro. The same ten-step fit, gradient checks,
native comparisons and plots are recorded in its linked audit.

The [local structural continuation](docs/LOCAL_STRUCTURAL_OPTIMIZATION.md)
reduces the same median to **5.26 s without preparation**, or **2.83 s with
qualified RES primitives**, keeping all 36 controls live. Optional damped
Gauss-Newton reaches the previous ten-step objective in two steps: **10.34 s**
without preparation. RES preparation costs 490 s once for these points and
pays back after about 200 comparable evaluations. [Results, native checks and
plots](audit/local-structural-2026-10-30/README.md) include 175 passing tests.

The [direct/optimizer continuation](docs/DIRECT_OPTIMIZER_ROUND2.md) adds direct
W-outer RES and exact fitting of the QE/MEC/RES amplitudes inside adaptive
Gauss-Newton. The recommended ten-step trial uses tighter DIS quadrature after
an independent check caught a derivative-tolerance miss in the first trial.
It reaches **chi2/N=2.656 in 41.35 s** of descent work, versus 2.762 in 63.30 s
for the original direct fixed-radius trial. The common chi2/N<=2.8 target takes
**18.43 s instead of 58.50 s**. All 36 controls remain fitted. Setup/refinement
are separate costs; batching and exact PDF slicing remain optional.

General QPM/BY structure functions and direct QPM/Aivazis densities are
independently reviewed; see [DIS densities](docs/GENERAL_DIS_CROSS_SECTIONS.md).
All represented XML controls, PDF aliases, off-shell masses and standalone
execution have bounded evidence. [Two CC finite bins](docs/GENERAL_DIS_INTEGRALS.md)
also pass native-node, derivative and refinement checks. Broader full-support profiles, nuclear folds and tune closure remain active work. The original
C12 implementation and its 36 controls are unchanged.

The latest bounded additions include [live nuclear histogram quadrature](docs/NUCLEAR_HISTOGRAM_QUADRATURE.md),
[empirical MEC shape](docs/EMPIRICAL_MEC_PORT.md), and MK angular/massless-current
profiles in the [weak resonance report](docs/WEAK_RES_PORT.md). Fixed-radius nuclear
folds, broader empirical rate closure, further MK profiles and general DIS/AGKY/KNO
qualification are active. Native DIS total-integrator failures remain separate
from the pure integral's refinement. No full tune is qualified.

The latest bounded qualifications add the [full-support CC DIS profile](docs/GENERAL_DIS_FULL_INTEGRALS.md),
[empirical weak MEC reweighting](docs/EMPIRICAL_MEC_REWEIGHT_PORT.md), MK outgoing-lepton
point projection, and [separately checked CEvNS integrals](docs/CEVNS_INTEGRALS_PORT.md).
Native adaptive DIS totals, other profiles, nuclear folds and full-tune closure
retain their separate open status.

The [general DIS outgoing-lepton point projection](docs/GENERAL_DIS_PROJECTION.md)
now has120 native points, complete represented XML evidence and isolated execution.
[Normal empirical NC MEC](docs/EMPIRICAL_MEC_NC_PORT.md) is qualified with its
selected nuclear Ahrens/QELXSec child and all10 XML controls. Empirical reweight
panel repairs preserve accepted nominal values; the reproduced near-root numerical
derivative case remains explicitly unqualified. The [DIS integration report](docs/GENERAL_DIS_FULL_INTEGRALS.md)
records an exact-duplicate-cut derivative repair and its old-native-evidence bridge;
full NC/EM acceptance remains pending. No full tune is qualified.


[MK free-nucleon totals and three outgoing-lepton bins](docs/WEAK_RES_PORT.md)
now have bounded native/refinement/gradient qualification: 30 XML coordinates
for two E=1.5 GeV total operators, and 29 coordinates for three E=5 GeV bins.
The NC supported-density integral is explicitly distinct from the failing
literal native NC total. The named NoPauliBlock/MKCC/MKEM/Galster/Dipole,
UseAuthorCode=false profile has 262 native configurations, 13 focused tests
and four isolated standalone cases. Nuclear folds, alternative providers,
author-code totals/bins and cached totals remain separate work.

[Original Rein–Sehgal coherent pion](docs/COHERENT_RS_PORT.md) adds 192 native
points, three full xy totals, all three active XML controls at two derivative
steps, and three interior energy derivatives. Independent native adaptive totals
agree within 3.39e-10 relative; isolated values/JVP/VJP pass without GENIE/ROOT.
The original scalar adaptive tolerance discrepancy remains documented, and the
default Vegas procedure is not qualified. Other coherent models, Rein diffraction
and full named-tune closure remain open; the C12 implementation and its 36 controls
are unchanged.

The [portable LHAPDF grid profile](docs/LHAGRID_PORT.md) now has37,240 native values,
four regular-coordinate derivative stencils, eight focused tests and four isolated
eager/JIT/JVP/VJP cases. It covers the exact external cteq6 member0 single-Q-subgrid
logcubic/ForcePositive1 profile in-grid. HEDIS and full high-energy tune closure
remain separate work.

[General AGKY and KNO](docs/GENERAL_AGKY_KNO.md) now have a sealed bounded package:
all37 AGKY,66 uncached-KNO and39 cached-factor XML controls, finite-W histogram
integrals, source/status bridges and38 isolated cases. The seal verifies733 native
configurations and679,298 rows. Cached cross-section integrals and full tune
composition remain open.

[Full-support DIS NC and EM profiles](docs/GENERAL_DIS_FULL_INTEGRALS.md) now pass
all27 XML coordinates at two derivative steps, independent refinement and isolated
execution. Each seal verifies112 native receipts and runtime/configuration identity;
large scientific caches remain local with versioned payload hashes. The exact
E10 C12/proton, SF/PDF-floor0.91/0.86 profiles do not qualify default-floor tunes,
native adaptive Integral results or nuclear folds.

[Bardin radiative inverse muon decay](docs/BARDIN_IMD_PORT.md) now has sealed
converged and native-QK31 integral profiles: six fixtures and 36 kinematic finite
differences per profile, plus 18 isolated cases. The native-QK31 density matches
1,296 native points. The broad converged-profile boundary discrepancy and the
limited scalar native-adaptive comparison remain explicit; complete tune closure
is still open.

The latest bounded nuclear QE, stationary nuclear RES, MK-bin and diffraction
seals are indexed in [the execution report](docs/INCLUSIVE_PORT_EXECUTION.md). They add distinct value/derivative/operator evidence;
state averages and complete-tune qualification remain separate gates.

[The narrow cached-KNO integral](docs/GENERAL_AGKY_KNO.md) now has its own all66-XML seal, native
value/derivative refinement and isolated execution checks. Broader bins, full
totals and tune/nuclear composition remain separate work.

[HEDIS LO density](docs/HEDIS_PORT.md) now has a bounded all17-XML continuous-profile seal,
six discrete value profiles and four isolated operator cases. The ledger also
indexes stationary nuclear RS/BRS integrals and separate muon/tau diffraction
totals. HEDIS integrals/NLO and complete-tune closure remain open.

[Flux and target-number mixtures](docs/FLUX_MIXTURE_OBSERVABLES.md) now have a reusable observable interface with live normalization, explicit units, unweighted required-child checks and a bounded H/C NuElectron native/analytic derivative certificate. CompiledSum mixtures, moving energy thresholds and complete tune qualification remain open.

[Ordinary dark-DIS finite bins](docs/DARK_DIS_INTEGRALS_PORT.md) now have two independently reviewed stationary C12 selected-hit profiles: all28XML coordinates,112two-step checks,12/20rule refinement and isolated operators pass. Full totals, nuclear motion and complete tune qualification remain open.

[Full-support coherent-photon projection](docs/PHOTON_COHERENT_INTEGRALS.md) is independently accepted for C12,+14 at100TeV: value/log-energy derivative refinement,516096native density rows,two derivative steps and isolated operators pass. This qualifies the deterministic full-support density projection; owning native Integral and full tunes remain separate.

The [general named SuSAv2 QE compiled adapter](docs/COMPILED_SUSAV2_QE.md) is independently accepted for the saved C12/Ar40 point/bin profiles. Ten isolated operator profiles, three direct-value checks and38sealed native derivative comparisons pass with no native resampling. Numerical availability remains separate from native qualification; Default, general geometry and owning totals remain unqualified.

[Explicit component-sum flux observables](docs/COMPONENT_FLUX_MIXTURES.md) now preserve every required channel before weights and sums. The bounded GVLE Default anti-nue H1 native-total flux profile passes all7XML and4experimental derivatives,29native configurations and5guarded operator modes; normalized single-target abundance cancels exactly. Moving energy thresholds and complete tune qualification remain open.

The [baseline SuSAv2 MEC compiled adapter](docs/COMPILED_MEC.md) is independently accepted for five saved point/bin profiles, with 20 tests and 54 two-step native derivative comparisons. No native science was repeated. Weak profiles require the explicit diagnostic tensor; the original weak asset, optional W maps, owning totals and full tunes remain unqualified.

The opt-in [checked component sum](docs/CHECKED_COMPONENT_SUMS.md) preserves actual child value and gradient statuses, including failures that a finite raw kernel could conceal. Twenty-five tests and the saved 59-energy GVLE H1 recipe pass; public values and operators remain bitwise identical on the valid recipe. This adds no physics or tune qualification. Legacy composition remains unchanged.

The [full-support single-kaon reaction sum](docs/STRANGE_KAON_REACTION_INTEGRALS.md) is independently accepted at C12, positive muon neutrino and E=2 GeV: NN, NP and PP are complete and disjoint for this selected process list. The sum is 1.209859172262931e-12 GeV^-2 per nucleus; all six XML derivatives, all-axis refinement and saved additive direct/JIT/Jacobian/JVP/VJP evidence pass. Actual child statuses/errors are preserved. This adds 98 native configurations to the unchanged accepted NN evidence; owning stochastic Integral, wider profiles and full tunes remain unqualified.

The [named SuSAv2 QE default-domain projection](docs/SUSAV2_DEFAULT_DOMAIN.md) is independently accepted for Ar40 electrons at E=1 GeV: required proton/neutron contributions sum to 0.2732278122998032 GeV^-2 per nucleus. All 28 two-step native species-coordinate checks, ten isolated modes and independent full-domain measure reconstruction pass. The seventh XML coordinate, NSV-Q3Max=2 GeV, is locally inactive. Original tensors, source scaling and cut semantics are preserved; algorithm Default construction, stochastic owning Integral and full tunes remain separate.

The [complete matched nuclear QE radial value](docs/NUCLEAR_QEL_RADIAL_PORT.md) is independently accepted for the explicit C12 muon-neutrino E=0.8 GeV fixture: all 1,564 radial nodes pass, with native/pure relative difference 1.45e-10. Separate full p64 and r8 pure refinements change the result by 2.95e-8 and 6.00e-10. Remaining angular-axis refinement, nuclear XML/FF gradients, owning Integral and full tunes are not promoted.

The [SuSAv2 MEC EM default-domain projection](docs/SUSAV2_MEC_DEFAULT_DOMAIN.md) is independently accepted for Ar40 electrons at E=1 GeV: one inclusive response gives 0.043042090915534056 GeV^-2 per nucleus. All 14 native two-step XML checks, five isolated modes, independent guard-area and 64,897,458-row arithmetic checks pass. The original EM asset and native target scaling are preserved without pair duplication. Optional profiles, original weak-reader failure, stochastic owning Integral and full tunes remain separate.

The [bounded nuclear QE R0 derivative](docs/NUCLEAR_QEL_R0_BOUNDARY.md) now passes for the separate active-cutoff R0=.7 fm C12 fixture. Full live-rule AD agrees with an independently reconstructed native boundary reference to 1.94e-7 relative. This uses the source-derived normalized-boundary identity, with the native radial expectation and exact endpoint; nominal R0=1.4 relative tail accuracy, generic nuclear gradients, joint five-axis convergence and full tunes remain unqualified.

The [complete-support coherent AR total](docs/COHERENT_AR_FULL_TOTAL_ACCEPTANCE.md) is independently accepted at C12, +14 NC, E=1 GeV: all 4,032 outgoing nodes, three value/energy-derivative refinements, two complete native energy stencils and 30 isolated panel operators pass. The native total is 1.002230793773668e-12 GeV^-2 per nucleus. This selected scalar-energy certificate has zero active owning physics XML controls; general constant-tree derivatives, native COHXSecAR Integral and full tunes remain unqualified.

The [compiled full-domain QE/MEC subset](docs/COMPILED_TENSOR_TOTALS.md) is independently accepted for Ar40 electron EM at 1 GeV: three required rows, eight shared/owning XML coordinates, 20 actual isolated operators and 42 focused tests. Raw gradient qualification is retained; this subset does not qualify a complete tune or the stochastic owning Integral.

The [complete nuclear QE angular value refinement](docs/NUCLEAR_QEL_RADIAL_ANGULAR.md) is independently accepted over all1564 radii at fixed r4/p32. The orientation/transfer/azimuth rule doubles to32/64/48; the complete value changes by 1.16e-12 relative. Joint finest-rule convergence and integrated gradient/tune qualification remain separate.

The [bounded nuclear-control pilots](docs/NUCLEAR_QEL_BOUNDED_CONTROLS.md) are complete: two full radial measure rules and five conditional derivative cases. The coarse r4 normalization derivative misses its gate, while r8 passes; complete folded nuclear gradients and moving-interface terms remain unqualified. Measured warm cost is 19.55 seconds per conditional radius.

The [nominal R0 continuous-boundary reference](docs/NUCLEAR_QEL_R0_NOMINAL_REFERENCE.md) is independently accepted at 1.85e-7 relative to the native-derived composition. The literal finite-rule r4/r8 AD limitations remain, both one-ulp geometry conventions are explicit, and no production derivative or full-tune qualification changed.

The [dark-DIS owning-state value pilot](docs/DARK_DIS_OWNING_VALUE_PILOT.md) matches native and pure kernels over 13416 full-support nodes for one selected C12 u-valence row. Order2 to 4 changes the total by 0.2338%, so convergence, the 16-row sum, gradients and full tunes remain open.

The [nuclear QE derivative campaigns](docs/NUCLEAR_QEL_FF_ANCHOR.md) now include complete 42-coordinate momentum (B), angular (D) and radial (C64) refinements for the retained C12 fixture. All three individual gates pass. The [SRC/cutoff anchor](docs/NUCLEAR_QEL_BOUNDED_CONTROLS.md) is complete at its base rule. Joint finest-rule convergence, generic nuclear-control refinements, native fullfold derivatives and full tunes remain open. The [four-campaign checkpoint](audit/continuous-campaign-2026-11-02/four-campaign-completion-review/REPORT.md) is complete. The subsequent [single p64 removal diagnostic](audit/continuous-campaign-2026-11-02/radial-M1-qphi-p64-execution-review/REPORT.md) also completed: the scaled momentum derivative gap remains 7.55986e-6 against a 1e-7 gate after q/phi refinement. The subsequent [response attribution](audit/continuous-campaign-2026-11-02/radial-removal-attribution-review/REPORT.md) completed in 135.6 active seconds and localized the gap to explicit removal response below the fixed q0/Pauli join; the larger upper node/weight changes cancel. The subsequent [support-aligned tranche](audit/continuous-campaign-2026-11-09/removal-support-tranche/REPORT.md) identifies that feature and passes all 24 cases: dense/nearby momentum refinement and dense two-step removal/radius finite differences. The dense scaled removal gap falls to 1.97e-12. The opt-in split preserves default behavior; full radial/native derivative and tune qualification remain open.

The [selected dark-DIS value refinement](docs/DARK_DIS_VALUE_REFINEMENT.md) now passes both empirical axis gates at q12/x12. The explicitly overlaid profile remains separate from native default XML aliases; gradients, the full channel sum and owning Integral/tune qualification remain open.

The [compiled free CCQE adapter](docs/COMPILED_FREE_CCQE.md) now exposes the full COM density, transformed Q² density and explicit support-split total with all 42 XML coordinates and selected/full Jacobian/JVP/VJP. Ten focused tests, 14 existing-adapter regressions and three guarded standalone profiles pass. Saved native evidence is reused with checked source/cache identities; no native calculation was repeated. The unsplit native owning Integral, nuclear folds and complete tunes remain separate obligations.

The [selected dark-DIS Cut21 follow-up](audit/continuous-campaign-2026-11-09/parallel-tranche/dark-cut21/REPORT.md) closes the fixed-profile PDF/clipping regularity proof and independent x refinement, with two native finite-difference steps across 386,880 owning-density rows. This qualifies the selected continuous-density derivative at the explicit overlay28 point. Raw finite-rule gradient status remains 7; the old coincident-cut finite rule, full28 operator, default26 map, full16-row sum and native adaptive total are not promoted.

The [30-case prejoin-radius continuation](audit/continuous-campaign-2026-11-09/parallel-tranche/prejoin/REPORT.md) adds an opt-in `q0-forward` momentum split on the q₀-controlled side of the join. All 31 momentum-refinement, two-step radius-FD and retained-value gates pass at the failing radius and two nearby anchors, including the zero-join postjoin case. The center scaled radius gap falls from 7.46e-6 to 1.12e-10 against the unchanged 1e-7 gate. Default and earlier `pauli-forward` paths remain bit-identical on the regression matrix. This closes the bounded prejoin case; general branch coverage, full radial/native derivative qualification and complete tunes remain open.

### Outgoing CCQE and two family adapters

The [free CCQE outgoing extension](docs/FREE_CCQE_OUTGOING.md) supplies the energy
spectrum and finite energy/angle integrals, including both massive-tau branches.
Eighteen native finite-bin values and 336 two-step XML derivative comparisons
pass in the declared profiles; all 42 selected/full operators are exposed.

The [ordinary DIS adapter](docs/COMPILED_DIS.md) supplies checked QPM/Aivazis direct
and stationary outgoing densities, with explicit consumer/PDF aliases. Its 169
reference rows and 4,326 saved derivative comparisons pass. Explicit hit-quark
profiles are rejected until their activity masks are qualified. The
[non-FM Berger–Sehgal adapter](docs/COMPILED_COHERENT_BS.md) supplies checked densities
and support-split totals for both pion responses:264 density rows and four
C12 total profiles pass with 1,372 active saved derivative comparisons.

Checked composition now preserves child selections and rejects ambiguous shared
coordinates instead of dropping an unselected dependency. These bounded additions
do not promote owning stochastic integrals or complete tunes; the C12 anchor,
four bounded GVLE profiles and zero globally qualified tunes are preserved.

### Checked DIS, original coherent-pion and diffraction integrals

The [DIS integral adapters](docs/COMPILED_DIS_INTEGRALS.md) expose two finite-bin and
three fresh-total-density C12/proton anchors with checked full/selected operators.
All 182 saved native derivative comparisons pass; the QPM bin's native derivative
evidence covers seven of its 21 active columns. Off-anchor estimates remain
unqualified. These totals are distinct from native adaptive Integral.

The [original Rein–Sehgal adapter](docs/COMPILED_COHERENT_RS.md) covers checked xy
densities and three deterministic total profiles, with 192 native density rows
and 36 XML derivative comparisons. The [Rein diffraction adapter](docs/COMPILED_DIFFRACTIVE.md)
adds current-state densities and five total profiles, including tau and independent
phase/integrator caps: 192 point rows and 334 derivative comparisons pass.
All scientific comparisons reuse verified evidence and unchanged physics kernels.

Final integration passes 58 tests. Derivative availability retains each family's
explicit geometry/rule restrictions and raw status. Default stochastic or
history-dependent native integrals, general nuclear folding and complete tune
closure remain separate. The C12 anchor and four bounded GVLE profiles are
preserved; global nominal/full-XML tune counts remain zero.

## Remaining family interfaces (2026-11-09)

The checked common interface now includes [massless HEDIS](docs/COMPILED_HEDIS.md),
[single-kaon production](docs/COMPILED_STRANGE_KAON.md), and
[Patton CEvNS](docs/COMPILED_CEVNS.md). HEDIS keeps exact LO/NLO channel
anchors and explicit external PDF identities; its 17 XML coordinates are
separate from the five finite-bin kinematic coordinates. Single-kaon totals
retain the three required reactions and explicit shared XML bindings. CEvNS
checks density moments and transfer quadrature independently.

The [acceptance report](audit/continuous-campaign-2026-11-09/remaining-family-tranche/REPORT.md)
distinguishes live common-operator execution from source-exact reuse of the
expensive NP/PP kaon derivatives. Native default/stochastic integrals, broader
geometry and target profiles, and complete tune qualification remain open.
No native calculation or reference-source change was needed. The C12
regression anchor, four bounded GVLE profiles and zero globally qualified
tunes remain unchanged.

## Weak resonance, photon and dark-electron interfaces (2026-11-09)

[Weak resonance](docs/COMPILED_WEAK_RES.md) now has 17 exact RS/BRS
free-hit density and deterministic-total profiles. Fifteen profiles retain native
XML stencils; the two tau densities retain native values and standalone AD.
[Photon interfaces](docs/COMPILED_PHOTON.md) cover PhotonRES densities and
two finite bins, plus PhotonCOH densities and one bounded C12 complete-support
projection. PhotonCOH has no owning XML coordinates.
[Dark-electron interfaces](docs/COMPILED_DARK_ELECTRON.md) expose both velocity
modes, signed densities, finite/native-YLim projections and fresh totals, keeping
the native distinction between incoming free-electron bits and total-provider Z.

The [combined acceptance report](audit/continuous-campaign-2026-11-09/resonance-photon-dark-tranche/REPORT.md)
records 96 passing regression tests and 1,896 saved native XML derivative
comparisons. Photon selection bypasses and dark-electron pole/negative-interval
edge cases were fixed during review. No native calculations or raw physics
kernels were changed. These scoped interfaces do not qualify broader targets,
kinematics, stochastic/cache contexts or full tunes. C12, the four bounded GVLE
profiles and zero globally qualified nominal/full-XML tunes are unchanged.

## MK and dark-sector common interfaces (2026-11-09)

The [free MK interface](docs/COMPILED_RES_MK.md) exposes four density/projection
observables at 15 exact regular profiles, with 29 represented XML coordinates.
The [ordinary dark-DIS interface](docs/COMPILED_DARK_DIS.md) exposes densities
and two retained selected-hit W/Q² bins. Its nominal full-bin selection reports
the Cut21 panel tie; maximal regular subsets remain available.
The [dark-neutrino interface](docs/COMPILED_DARK_NEUTRINO.md) exposes explicitly
shared-mass densities and ordinary finite/full-range integrals with all eight
XML coordinates represented. Literal native Default totals stay separate.

The [combined report](audit/continuous-campaign-2026-11-09/mk-dark-tranche/REPORT.md)
records 82 integration tests plus two manifest regressions and 3,874 accepted
saved native XML derivative comparisons. Dark-DIS inactive/tied bin stencils
remain separate diagnostics. No new native calculations or raw-kernel changes
were needed. Nuclear MK, broader domains, owning native totals and full-tune
closure remain open. C12, four bounded GVLE profiles and zero globally qualified
nominal/full-XML tunes are unchanged.

## Checked dark-elastic, Pais and Bardin interfaces (2026-11-09)

The common compiler now binds [free Ahrens dark elastic](docs/COMPILED_DARK_ELASTIC.md),
[stationary Pais strange QE](docs/COMPILED_STRANGE_PAIS.md), and
[Bardin radiative IMD](docs/COMPILED_BARDIN.md). Their bounded evidence includes
2,921 density rows, 12 ordinary integrals and 1,672 native XML derivative
comparisons. The final nine-file integration suite passed 82 tests without
skips. Bardin owns no continuous physics XML; its empty XML operators confer
no kinematic derivative qualification. Positive converged Bardin point values
remain unqualified. A targeted Pais fixed-zero reverse-AD guard preserves the
raw physics and previously completed comparisons.

The [batch report](audit/continuous-campaign-2026-11-09/elastic-strange-bardin-tranche/REPORT.md)
records exact scopes, source reviews, provenance and execution receipts. No
new native calls or raw model changes were made. Broader nuclear/integral
profiles, owning native totals and physical tune closure remain open. C12,
four bounded GVLE profiles and zero global nominal/full-XML tunes are unchanged.

## Original headings 1, 15 and 16 closed (10 November 2026)

The [full-heading closure record](docs/HEADING_CLOSURE_1_15_16.md) independently closes the original runtime-inventory, CEvNS, and leptonic/IBD headings. This is 3 of the original 22 headings, with 19 remaining; earlier subproject batches are not counted as completed headings. The inventory accounts for all 86 pinned configurations and 23,102 native cases including helpers. CEvNS covers the full 3,351-ion catalogue and all source-defined branches. Leptonic/IBD includes checked observables, XML operators, native ownership/routing and the repaired Bardin integration decisions.

The final shared regression passed 47 tests, and all three requirement matrices have independent review. Exact ordered Bardin numerical parity is tied to the recorded Darwin arm64 CPU/x64 JAX runtime; guarded and converged profiles remain explicit. C12 and the four bounded GVLE profiles are preserved. Global nominal and full-XML tune qualification remain at zero; other physics, build/asset prerequisites, tune closure and performance obligations retain their original scope.

## Original heading 2 closed (10 November 2026)

The [full XML catalogue](docs/FULL_XML_CATALOGUE.md) has passed independent
review across all 86 configurations, 12,019 factory/helper configurations and
18,950 XML declarations. It records consumer identities, native defaults and
recursive resolution, dynamic coordinates, activity and construction dependencies.
The completed original headings are **1, 2, 15 and 16: 4 of 22**, with 18
remaining. The [current campaign](docs/HEADING_CLOSURE_2_14_18.md) continues
full headings 14 and 18. Catalogue closure does not add numerical physics or
tune qualification; the C12 anchor and four bounded GVLE profiles are unchanged.

## Original headings 2, 14 and 18 closed (10 November 2026)

The [full-heading closure record](docs/HEADING_CLOSURE_2_14_18.md) accepts the
complete XML catalogue, coherent-pion/diffractive coverage, and high-energy
lepton/photon/anomaly-gamma coverage after independent reviews. Coherent
coverage includes RS, BS, finite-mass BS, Alvarez–Ruso and Rein diffraction,
complete physical support, direct source branches, XML operators, native
ownership and routing. The exact public AR adaptive replay passed its unchanged
combined convergence gate; its saved state graph was independently reconstructed.

The [high-energy interfaces](docs/HEADING18_HIGH_ENERGY.md) retain divergent
PhotonRES support explicitly and distinguish physical JAX calculations from the
pinned-platform literal PhotonCOH helper. Final-source migrations reuse saved
native observations; retained failures and source/runtime exclusions remain visible.

The completed original headings are **1, 2, 14, 15, 16 and 18: 6 of 22**, with
**16 remaining**. This counts original headings, not implementation subprojects
or percentage of effort. The C12 anchor, four bounded GVLE profiles and zero
globally qualified nominal/full-XML tunes remain unchanged.
