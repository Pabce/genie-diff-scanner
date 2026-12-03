# G21 dependency audit

**2026-11-15 correction and campaign:** [Heading 5 is reopened](PORT_HEADING_STATUS.md) after a native LocalFGM empty-histogram sampler counterexample. **7/22 original headings remain accepted.** Its sealed nonempty-histogram results remain valid in their documented domains. Full headings 6, 7 and 8 are in progress; heading 3 remains deferred for a real EvtLib asset. No new whole-tune qualification is claimed.

The in-progress [general NewQEL interface](NUCLEAR_GENERAL_QEL_PORT.md) distinguishes the conditional-success state law from explicit finite spectral histories. The newly identified SF2D retry exhaustion and unprovided-target zero reset are implemented and under qualification. It also preserves the accepted LocalFGM empty-histogram atom. The Pauli-CDF reduction, optional EffectiveSF component quadrature and resumable public operator execution remain under qualification. Complete source measures, support checks and separate value/derivative gates are retained.

**2026-11-02 GVLE flavor update:** [Four bounded free-H total profiles](TUNE_GVLE_FLAVORS_PORT.md) are accepted at 5, 20 and 80 MeV (+12, -12, +14, +16). The -14/-16 Default lists contain an IBD channel rejected by their selected native model; those inclusive totals remain unsupported. Full tune qualification remains open.

**2026-11-01 reviewed campaign update:** [Six bounded component profiles](REVIEWED_CAMPAIGNS_2026_11_01.md) have passed saved-evidence review. Complete tune qualification remains open; the C12 36-control regression and its gates are unchanged. The resumed tranche uses at most two Sol/Luna subagents.

The [active inclusive-port execution](INCLUSIVE_PORT_EXECUTION.md) preserves this
G21 evidence and adds independently scoped interfaces/oracles and model families.

The [2026-10-31 full-port plan](FULL_GENIE_PORT_PLAN.md) expands the programme
to the pinned GENIE inclusive-model inventory. This document remains the G21
evidence record; its C12/36-control qualification does not certify other tunes.

**Scope update, 2026-10-30:** phase one is XML-configurable controls, including
optional XML reads with code defaults. Internal-only and microscopic tensor/PDF
parameters are phase two. The [generic XML catalogue](XML_PARAMETER_CATALOGUE.md)
supersedes the curated static file list as the extraction method; the historical
findings and runtime checks below remain complementary evidence.

Date: 2026-10-29. Evidence level: **local source and XML inspection**. The
student's exact tune/build has not been supplied. Sections below retain the
initial static audit findings. A subsequent [live runtime export and derivative
prototype](RUNTIME_AND_BOUNDARIES.md) resolves the provisional local profile,
verifies all eight override responses, and records the cut-service limitation.
Static questions marked unresolved below should be read with that addendum.

The later [C12 QE implementation](QE_C12.md) also found that both local QE
species tables are missing their final q0 row. Their explicit, hash-restricted
compatibility policy and physical value/derivative checks are recorded there.

## 1. Audit boundary and evidence

The provisional starting profile is G21_11a_00_000, probe 11, explicit `EM`
generator list, and nuclear targets. This is a candidate profile based on the
local G21_11a XML, not a claim about the student's resolved configuration.
Other G21 suffixes/custom overlays require separate resolution.

The [manifest](../../audit/local-g21-2026-10-29/manifest.json) records 142 selected
GENIE/scanner source and configuration files, 1,895 XML parameter declarations,
239 lexical parameter-access candidates (177 distinct literal keys; 17
nonliteral occurrences), and eight named data assets. Counts include inactive
branches, alternative configurations, duplicate declarations and framework
method declarations. They are **not** counts of independent active parameters.

The [collector](../../scripts/collect_source_audit.py) uses a curated
[file scope](../../config/audit-scope.json), not a complete C++ dependency resolver.
The XML inventory ignores commented-out entries. The C++ inventory records
literal keys and nonliteral expressions for manual review; it cannot prove
reachability, resolve macros, or discover every hard-coded physics constant.

Evidence files:

- `manifest.json`: repository identities, selected-file hashes, asset availability.
- `xml-parameter-candidates.csv`: declaration, parameter set, type and source value.
- `parameter-read-sites.json`: source path, line, key/expression and review status.
- `g21-vs-gem21.json`: parsed parameter differences between five tune files.

All are in [the snapshot directory](../../audit/local-g21-2026-10-29).

## 2. Configuration resolution must precede equivalence claims

GENIE `Algorithm::FindConfig` loads algorithm Default and selected sets, shared
Common* lists and the Tunable registry; these are not interchangeable sources
of defaults. Runtime overlays and XML search precedence also matter.
Source: `src/Framework/Algorithm/Algorithm.cxx`, especially `FindConfig`.

The local G21_11a and GEM21_11a files name the same four EM cross-section
algorithms, but their default generator lists differ: G21's Default list is
weak-interaction oriented; GEM21's is EM. GEM21 explicitly declares
`EM-Q2-min=0.02` in its tune CommonParam; G21_11a does not contain that entry.
The base CommonParam does, but this audit does not establish the runtime
fallback or applied value. Explicitly resolve `EM`, active cuts and overrides.
Do not substitute GEM21 merely because its name looks convenient.

Required runtime receipt: full tune identifier, ordered XML paths and actual
loaded files, recursively resolved registries, enabled interaction list, applied
cuts, algorithm selectors, binary/libraries, data assets and numerical settings.
An override must be shown to reach each dependent subalgorithm. A configured
number that is never read in the EM branch is not an effective tuning parameter.

## 3. Inclusive dependency graph

```mermaid
flowchart TD
    O[Experimental observable and kinematics] --> S[Sum enabled EM components]
    S --> Q[Hybrid QE selector]
    Q --> QT[SuSAv2 nuclear QE]
    Q --> QF[Rosenbluth free nucleon]
    QT --> T[Tensor loading, interpolation and contraction]
    S --> M[SuSAv2 MEC]
    M --> T
    S --> R[Berger-Sehgal RES]
    R --> H[EM helicity amplitudes, form factors, resonance data]
    S --> D[KNO-tuned DIS]
    D --> P[QPM cross section, BY structure functions, BYPDF, GRV98LO]
    D --> A[AGKY multiplicity probabilities and low-W suppression]
    R --> J[Shared RES/DIS boundary Wcut]
    D --> J
    R --> F[Scanner initial-state integration]
    D --> F
    F --> N[LocalFGM, nuclear density, binding, boosts, support]
```

This graph summarizes mathematical dependencies, not the order of function
execution. Tensor nuclear QE/MEC must not receive a second Fermi fold. The
free-nucleon QE branch and additional models need their own capability entries.

### QE

`HybridXSecAlgorithm/SuSAv2-QEL` selects
`SuSAv2QELPXSec/SuSAv2` for complex nuclei, with explicit electron free-nucleon
overrides to `RosenbluthPXSec/Default`. Nuclear EM QE selects proton/neutron
SuSAv2 response types according to the hit nucleon. Target mapping, removal-energy
differences and Fermi-momentum scaling live in `SuSAv2QELPXSec`.

The nuclear result depends on the response grid, its support and bilinear
interpolation, the Rosenbluth tensor contraction, species factors (`Z/2` or
`N/2` in the inspected scaling function), target mapping, optional Q-value
shifter, and `QEL-EM-XSecScale`. Reproduce those conventions before introducing
a different physical interpretation. A removal-energy change can cancel when
the same parameter is used for both target and reference tensor; a genuine zero
sensitivity is different from a missing derivative.

Sources: `config/HybridXSecAlgorithm.xml`, `config/SuSAv2QELPXSec.xml`,
`src/Physics/QuasiElastic/XSection/SuSAv2QELPXSec.cxx`,
`src/Physics/HadronTensors/TabulatedLabFrameHadronTensor.{h,cxx}`,
`src/Framework/Numerical/BLI2DNonUnifObjectGrid.h`.

### MEC

`SuSAv2MECPXSec/Default` uses the carbon inclusive EM tensor in its XSec path.
For another target, the inspected scaling includes
`(A_target/A_carbon)*(kF_target/kF_carbon)^2`, plus a Q-value/removal-energy shift.
It applies the physical Q2 cut before returning the EM-scaled cross section;
the optional MEC scaling algorithm is another possible dependency.

The pn/pp tensors are used by `PairRatio`, a distinct method. They must not be
summed on top of the inclusive tensor. The active interaction-list convention
still needs runtime inspection to prevent duplicate inclusive contributions.
The empirical-MEC conditional shape and finite-retry issues in the G18 history
do not define the SuSAv2 MEC calculation.

Sources: `src/Physics/Multinucleon/XSection/SuSAv2MECPXSec.cxx`, especially
`XSec`, `PairRatio`, `Qvalue`, `LoadConfig`; `config/G21_11a/MECInteractionListGenerator.xml`.

The later [MEC implementation audit](MEC_C12.md) confirms one inclusive EM
interaction and a complete C12 response table. The external EM correction is
-2*Eb_C12, so unlike the C12 QE shift, the removal-energy dependence does not
cancel. Native point/bin derivative checks are now recorded there.

### RES

`BergerSehgalRESPXSec2014/EM-NoPauliBlock` uses the BSKLN base implementation.
Its EM configuration disables the MiniBooNE GA/GV switches. The relevant graph
includes FKR quantities, EM proton/neutron helicity models, resonance masses,
widths and oscillator indices, Breit-Wigner weights/normalizations, selected
resonances, species factors and the RES/DIS join. `RES-Mv` and `RES-Omega` enter
the kernel; `RES-EM-XSecScale` controls the EM scale.

The EM helicity models are requested directly from AlgFactory in code, so an
XML-only dependency walk would miss them. Width truncations and the integral
implementation must also be inspected; the scanner can use Integral() through
its shape-normalization path when that mode is enabled.

Sources: `config/BergerSehgalRESPXSec2014.xml`,
`src/Physics/Resonance/XSection/BSKLNBaseRESPXSec2014.cxx`,
`RSHelicityAmplModelEMp.cxx`, `RSHelicityAmplModelEMn.cxx`, `FKR.cxx`,
`src/Framework/ParticleData/BaryonResUtils.cxx`, `src/Framework/Utils/BWFunc.cxx`.

### DIS and nonresonant background

`KNOTunedQPMDISPXSec/Default` calls `QPMDISPXSec/Default`, then applies
`DISRESJoinSuppressionFactor`. Its structure-function graph is
`BYStrucFunc/Default -> BYPDF/Default -> GRV98LO/Default` in the inspected XML.
Preserve scaling variables, low-Q2 prescriptions, flavor and hit-nucleon
bookkeeping, longitudinal corrections, nuclear modifications, and any active
charm treatment. Dynamic charm-model selection remains a runtime-audit item.

The joining factor depends on `AGKYLowW2019::MultiplicityProb`, including
normalization and low-multiplicity weights. Inclusive predictions therefore
depend on part of a hadronization model even though final hadrons are not
generated. Final-state decay/intranuclear transport parameters are not thereby
included in the inclusive calculation.

For a state below Wcut, the structure is schematically

    sigma_DIS_lowW = DIS_scale * NRB_scale * suppression * sigma_DIS_unscaled

Above Wcut the extra NRB factor/suppression is absent. RES is vetoed at its own
configured join boundary. Equality conventions must be preserved from code.
The cached joining spline uses nodes whose range depends on Wcut. Separately
compare the direct suppression law and native spline approximation: parameter
dependence of the numerical cache is not automatically physical sensitivity.

Sources: `src/Physics/DeepInelastic/XSection/{KNOTunedQPMDISPXSec,QPMDISPXSec,BYStrucFunc,QPMDISStrucFuncBase}.cxx`,
`src/Physics/DeepInelastic/XSection/BYPDF.cxx`,
`src/Physics/PartonDistributions/GRV98LO.cxx`,
`src/Physics/Hadronization/AGKYLowW2019.cxx`.

### Nuclear integration and observables

The scanner's model-aware RES/DIS path applies initial-state motion before
evaluating the elementary kernel, with FermiMover binding, boosts, Jacobians,
thresholds and generator phase-space checks. Its default nuclear model for
this G21 family is LocalFGM. Follow the scanner's actual deterministic measure,
including momentum histograms and species weights, before changing numerical
representations. Correlated/SRC variants remain in full scope but need separate
support and validation; static parameter availability is not scanner support.

Sources: scanner `src/detail/initial_state_folding.inc` and `evaluation.inc`;
GENIE `src/Physics/NuclearState/{LocalFGM,FermiMover,NuclearUtils}.cxx`,
`src/Framework/Interaction/{KPhaseSpace,KPhaseSpaceCuts}.cxx`.

## 4. Full parameter-scope ledger

Every implemented model will need a reviewed catalogue with canonical name,
GENIE alias, unit, domain, shared identity, dependencies, branch applicability,
origin, derivative status and validation evidence. The following families are
the initial scope, not a claim that all are active in G21 EM.

| Family | Examples and origin | Required handling |
| --- | --- | --- |
| Channel rates | Five EM scale parameters in the user's fit | Preserve DIS/NRB coupling; validate all component derivatives |
| RES vector/amplitudes | RES-Mv, RES-Omega, conditional GVCAL coefficients | Port full formulas; classify branch-dependent coefficients |
| RES axial/weak | RES-Ma, RES-Zeta, RES-CA50, CKM, weak constants | Catalogue; determine genuine EM inactivity from data flow, not names |
| Resonance data | Masses, widths, indices, selected list, width cutoffs | Continuous data versus discrete species/indices; propagate normalization |
| DIS structure functions/PDF | BY-A/B, BY-Cs*, BY-Cv*, BY-X*, PDF-Q2min, low-Q2 settings | Differentiate all active formulas and coordinate transforms; document grid-internal parameters |
| Low-W multiplicity | KNO-EM-Alpha/Beta/LevyC, DIS-HMultWgt-*-EM-*, Wcut | Normalized probabilities, finite multiplicity sums and moving thresholds |
| Nuclear external controls | Removal-energy entries, kF entries, density parameters, LFG momentum bounds, SRC settings | Parameter-dependent measure, support and bindings; some require new model coverage |
| Tensor external controls | Scale, target/reference shifts, optional QvalueShifter/MECScaleVsW | Expose actual dependencies; preserve cancellations and table support |
| Tensor internal physics | Form factors, nuclear dynamics/current parameters used to construct tables | Requires underlying parameterized response calculation; fixed grids cannot provide these derivatives |
| Free-nucleon QE | Selected form-factor model and its coefficients | Separate hybrid branch and subsequent model audit |
| Physical constants | Lepton/nucleon masses, electromagnetic coupling, density/response constants | Record config, catalogue or hard-coded origin; explicit inputs where in model scope |
| Kinematic cuts | EM-Q2-min, physical thresholds | Explicit analysis/model configuration; moving-boundary derivatives if varied |
| Numerical controls | Node counts, sample counts, tolerances, cache layout | Excluded from physics fit vector; validate convergence |
| Discrete selectors | Algorithm, nucleus identity, channel/resonance set, switches | Separate model configurations; no fabricated continuous gradient |
| Downstream event controls | FSI, decays, final-state sampling | Outside this inclusive observable unless an explicit selection/response depends on them |

The initial eight-parameter benchmark does not close this ledger. Completion
requires every candidate to be classified, dynamic keys expanded and hard-coded
or external-input dependencies reviewed. Unsupported dependencies must be
reported, never accepted as frozen numerical inputs with zero gradients.

## 5. External assets and runtime replacement

All eight assets listed in the manifest were present locally. Required starting
nuclear responses are the carbon QE EM proton/neutron and inclusive MEC EM
tables. The inventory also includes QE fallback and MEC pair-ratio auxiliary
tables. GRV98LO reads `data/evgen/pdfs/GRV98lo_patched.LHgrid` in this source;
the default path is not the optional LHAPDF configuration.

`FermiMomentumTables.xml` is included among the hashed configuration files;
G21_11a selects the SuSA table. A candidate GENIE particle catalogue is hashed,
but actual runtime overrides must still be recorded. No tensor/PDF payload was
copied into this repository.

| Existing dependency | Planned production replacement |
| --- | --- |
| GENIE registries, AlgFactory, ROOT interaction objects | Validated explicit configuration/parameter objects and pure functions |
| ROOT vectors/histograms/interpolation | JAX arrays and documented invariant transformations/measures |
| GSL quadrature | Boundary-aware quadrature with independent value/derivative convergence checks |
| Native tensor/PDF files | Versioned model-input assets, portable parsers and interpolation; no runtime GENIE |
| GENIE event generation/ROOT IO/Pythia | Not required for inclusive production prediction |
| GENIE and scanner binaries | Isolated development reference adapters |

Static source headers refer to a top-level LICENSE that is absent in this local
checkout. Before code/data redistribution, establish upstream terms and asset
attribution. This is a provenance task; it does not block local design work.

## 6. Open items and completion criterion

1. Resolve the student's full tune/build/overlays and benchmark dataset.
2. Export live recursive registries and interaction lists; verify cut application.
3. Review all candidate parameters, generated keys, optional algorithms and
   constants outside GetParam; establish an active EM dependency closure.
4. Confirm component multiplicities, tensor conventions, particle data, PDF
   interpolation and shape-normalization settings with bounded runtime probes.
5. Audit boundary topology and native cache artifacts, especially Wcut and
   low-W multiplicity transitions; separate physics and discretization effects.
6. Obtain the source/provenance of underlying tensor calculations and specify
   how their internal continuous parameters will become differentiable.

This first audit is sufficient to organize implementation. It is not a closed
runtime dependency graph, a port of G21, or validation of any new predictions.


## 7. Elementary RES/DIS runtime closure (2026-10-29)

The static audit above is retained as history. [RES_DIS.md](RES_DIS.md) records
the implemented elementary slice and its [current receipts](../../audit/res-dis-2026-10-29/summary.json).
The 18 EM resonance p/n channels, their line shapes, BY/GRV structure functions,
direct AGKY suppression and shared Wcut now have standalone implementations.
Specific findings supersede source-only assumptions:

- The active GRV backend is ROOT triangular interpolation, verified from library
  symbols and numerical probes. GSL bilinear is an inactive source alternative.
  PDF cell diagonals and their parameter-dependent crossing positions are part
  of the integration contract.
- GRV's Q²<=.8 -> .80001 rule makes the nominal PDF floor a discontinuity for
  floor variation at low Q². A zero derivative must not be advertised there.
- The native BW normalization cache and its finite-step quadrature are numerical
  artifacts. The standalone kernel recomputes a converged normalization, with
  differences and an adaptive native-BW derivative oracle explicitly recorded.
- AGKY consumes KNO-Alpha/Beta/LevyC-vp/vn for electrons; the KNO-EM-* entries
  present in this XML are not the keys read by the selected implementation.
- EM charm subtraction is inactive when process checks are retained. Using
  kIAssumeFreeNucleon would also bypass the DIS scale and is not the reference
  setup used here.
- Direct EM W support starts at the neutron mass plus the native small photon
  threshold/margin, not at an assumed charged-pion threshold. The BW and DIS
  components impose their own zeros. The reference retains these distinctions.

The elementary support statement above needs a nuclear DIS qualification:
`KPhaseSpace::WLim` explicitly raises the physical DIS floor to neutron+pion,
in addition to the join's reconstructed-W threshold.

## 8. C12 nuclear dependency closure (2026-10-29)

[NUCLEAR_RES_DIS.md](NUCLEAR_RES_DIS.md) supersedes the earlier open nuclear-fold
status for this one branch. C12 LocalFGM density, histogram normalization,
target/remnant masses, boost/Jacobian, phase-space support and the nuclear DIS
factor are parameterized. The full nuclear inelastic tree has 97 scalar inputs.
The scanner's RES/DIS fold has no extra conditional accepted-state factor.
RFG removal energy is inactive in its default remnant-mass binding branch.

The scanner's default cached DIS joining and uncached direct joining are
different off-shell contracts. Both now have explicit modes, and the spline
coefficients in the cached mode remain parameter-dependent. Changing the
first-positive-bin topology of that spline, the integer momentum-histogram
topology, SRC tail, or binding selector requires an explicitly unsupported
branch, never a hidden constant or fabricated zero gradient.

Microscopic response/PDF construction, other nuclear branches and broader target
coverage remain implementation obligations. C12 component closure is not full
G21 or underlying-physics closure.

## Fit specialization and parameter scope

The prepared C12 fit is an explicit eight-control specialization, not a replacement of the general parameter tree. It retains Wcut dependence in native spline construction and proves physical joins inactive over its support; outside that domain it rejects evaluation. Fixed masses, widths, nuclear parameters and assets require fresh preparation when changed. See [FAST_C12_FIT.md](FAST_C12_FIT.md).

## Next coverage target (2026-10-30)

[ALL_G21_PARAMETERS.md](ALL_G21_PARAMETERS.md) records the expanded implementation
priority: review the full configuration catalogue, support arbitrary free
subsets of current inputs through dependency-aware preparation, and implement
missing response/branch dependencies. Matching the student's optimum is no
longer an acceptance gate. The counts of current scalar inputs and runtime
registry keys remain distinct from independent active tuning parameters.

## Moving-cut and extreme KNO findings (2026-10-30)

The [moving-cut implementation](MOVING_WCUT_FIT.md) now retains RES support and
the DIS surface term when Wcut enters the nuclear support. Multiplicity changes
at the native cached spline's moving knots can cause genuine discontinuities;
piecewise gradients and explicit neighboring-branch comparisons are used.
This does not introduce a smoothed joining prescription.

The expanded descent also exposes a separate native numerical limitation:
`AGKYLowW2019.cxx:669` computes Levy weights with direct powers and Gamma.
At a fitted positive but tiny neutron multiplicity mean this overflows and
produces NaN cached joining factors. The standalone log-normalized evaluation
is finite; exact native endpoint equivalence is unresolved in this region.
The source/outputs and a single-coefficient finite control are recorded in the
[snapshot](../../audit/moving-cut-2026-10-30/README.md).

The [compatibility continuation](GENIE_COMPATIBLE_FIT.md) treats this native
failure as an excluded implementation domain. The guard follows both species,
all allowed multiplicities and the continuous W range through the larger of
the resolved 3-GeV KNO/PYTHIA transition and Wcut+0.1. A native private-method
oracle validates the conservative constraints without changing GENIE. The
fresh fitted endpoint is inside the constraint and passes native checks.

The longer 36-control fit subsequently exposed an uninitialized internal
`AGKYLowW2019::fForceNeuGenLimit`. This is **not an XML-configurable control**:
the current class declares and reads it without initializing or loading it.
Native replays demonstrated both cap-10 and cap-18 suppression above the first
eleven-particle threshold. `NativeKNOConstraints` now bounds Wcut below that
threshold (2.335267203 GeV with its margin), where the two integrated
prescriptions agree. The [long-fit report](LONG_GAUSS_NEWTON.md) preserves the
rejected unrestricted trajectory and the constrained continuation. This adds
an implementation-compatibility restriction, not a new fitted parameter.

## All-supported-control execution

The [36-control fit](ALL_XML_FIT.md) now has a live sparse quadrature consumer
for the entire reviewed XML capability ledger. Width-limit normalizations and
support, BY/PDF partitions, the nuclear measure and joining spline remain in
the derivative graph. This does not reclassify unreviewed, inactive, discrete
or table-internal catalogue entries as implemented controls.

The [optimized consumer](ALL_XML_OPTIMIZATION.md) computes shared current-vector
normalizations and native spline coefficients once, retaining their Jacobians
and contracting accumulated kernel adjoints. Moving nodes/measures remain in
AD. Coarser integration partitions do not change the native 300-knot spline.
All 36 columns pass finite differences and full-data old/new/refinement checks;
the native KNO policy and GENIE/scanner implementations are unchanged.

The [local structural continuation](LOCAL_STRUCTURAL_OPTIMIZATION.md) factors
the angular algebra and differentiates geometry through fused pullbacks. Its
optional RES primitives cache only the explicitly fixed dependencies of the
current XML scope. R0, Wcut, width caps/normalizations, Mv/Omega and scales remain
live. Dependency changes invalidate preparation; current-vector value and all-
column derivative checks qualify interpolation, with a direct adaptive fallback.
This is not an expansion of the XML capability ledger. Reordered DIS remains
experimental and slower; the production path keeps the native PDF and spline.

## W-outer direct RES and profiled XML amplitudes

The direct RES continuation evaluates hadronic factors once per outer W node and
integrates nuclear moments within native momentum bins. Wcut and width-cap fluxes
are explicit Leibniz terms, including coincident resonance caps; normalizations,
Mv/Omega, R0 weights and the p=0 atom remain live. It introduces no prepared
response table. Unimplemented future moving-mass/density/common dependencies
are rejected, preserving the current 36-control scope without claiming generic
support for unseen parameters. See [RES_W_OUTER.md](RES_W_OUTER.md).

QE/MEC/RES XML amplitudes can be solved as three nonnegative fitted coefficients
at every nonlinear point. Unit-response evaluation and exact recombination keep
the full 36-column physical Jacobian; the optimizer separately uses an exact
33-coordinate profiled residual Jacobian. No amplitude is fixed, and degenerate
or changing-active-set profile derivatives trigger the explicit full-model
fallback. DIS/NRB remain separate live controls. Below Wcut they share a multiplicative
normalization; above-cut support can break that degeneracy. See
[PROFILED_OPTIMIZER.md](PROFILED_OPTIMIZER.md).

The [third performance pass](PERFORMANCE_ROUND3.md) changes evaluation order,
not parameter scope. Shared nuclear probabilities/atom and native spline
coefficients retain exact parameter Jacobians. Current-topology endpoint
identities replace redundant W sorting, while every selected endpoint remains
live inside AD. Fixed PDF vertices may be expressed as exact triangle planes;
the query coordinates and XML PDF floor remain differentiable. These operations
do not make any unimplemented tensor/PDF-production control XML-configurable.

The [fused x-outer DIS path](DIS_X_FUSED.md) reuses the native structure functions
across momentum panels and retains the current 36-control scope. The selected
discrete AD mode differentiates every numerical endpoint, node and weight,
including the exact logarithmic momentum Jacobian. Shared native spline and
nuclear-probability derivatives remain live. The alternative continuous-volume
plus Wcut-flux derivative is explicit and experimental; failed coarse self-FD
checks prevent its selection for the performance continuation.

The [direct x-coordinate contraction](DIS_X_CONTRACTION.md) changes algebra,
not the reviewed parameter set or quadrature. PDF/nuclear factors and the full
finite-mass angular density remain live; W/x and dp/p factors are cancelled
before ordinary AD. No analytic physics derivative, detached cache or inactive
XML coordinate is introduced. Optional endpoint sharing preserves the same
chain rule but is not selected after the timing comparison.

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
