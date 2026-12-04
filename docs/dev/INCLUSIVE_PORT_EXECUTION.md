# Inclusive port execution, 2026-10-31

This implementation pass is integrated on `codex/g21-audit`; the [full plan](FULL_GENIE_PORT_PLAN.md)
remains the scope contract. Infrastructure, implementation, native values, gradients
and tune closure have separate states. Existing C12 physics and its 36-control
fit API are unchanged. The full inclusive port is incomplete: no complete nominal
or full-XML-variation tune is qualified. The linked
[coverage ledger](../../audit/full-port-execution-2026-10-31/coverage-ledger.json)
keeps inventory, concrete family profiles and tune closure separate.

The [initial identity](../../audit/full-port-execution-2026-10-31/initial-identity.json)
verifies GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, preserves its unrelated
working files and hashes local libraries/build inputs. GENIE and genie-xsec-scan
are read-only. The [task queue](../../audit/full-port-execution-2026-10-31/task-queue.json)
and [resume note](../../audit/full-port-execution-2026-10-31/RESUME.md) identify owners,
partial states and next actions. Family evidence adds narrower identities and
explicit source/asset dependencies; the initial identity is not qualification.

## Integrated slices

- [Inventory](FULL_PORT_INVENTORY.md): 55 class dispositions, optional reads and
  86 native registry exports under verified tune/CMC/base precedence. The first
  base-first GXMLPATH pass is preserved as an unpromoted diagnostic. The corrected
  pass checks 21,416 XML selections; 69 default graphs retain unresolved references.
- [Elastic form factors and free EM](ELASTIC_PORT.md): six elastic and three axial
  providers at recorded native points, 133 consumer/key derivative coordinates;
  direct Rosenbluth/BBA07 has 39 active XML columns, native support checks and
  independent Q²-bin integrals. This is not all P10/P11 or full G21 tune closure.
- [LS/MK and transverse-enhancement providers](QEL_FORM_FACTORS_PORT.md):
  91 provider-coordinate occurrences and eight active TE map coefficients with
  native values, two-step XML derivatives and standalone checks. Complete
  cross-section combinations remain separate.
- [Free weak QE](FREE_WEAK_PORT.md): Llewellyn–Smith CC with 42 active XML
  coordinates and Ahrens NC with seven, covering the six flavors/signs on their
  allowed free targets. Native point values, two-step XML derivatives and moving
  Q² integrals pass. Ahrens native totals pass the sampled value/gradient checks;
  the [free COM profile](FREE_WEAK_COM_PORT.md) additionally qualifies all 42
  XML columns and support-split native integrals. Default unsplit native totals
  miss a narrow cutoff region (sampled discrepancies up to 1.34%) and remain
  a separate unqualified numerical contract.
- [Conditional nuclear measures](GENERAL_NUCLEAR_PORT.md): LocalFGM/SRC and BR
  histograms, binding/density services and selected joint removal branches; 75
  native cases. Native endpoint rounding is preserved in eager/JIT evaluation,
  including valid core-only distributions. [Radial statistics](NUCLEAR_RADIAL_PORT.md)
  now close the fixed-radius positive-removal normalization in the declared
  profile. [EffectiveSF](EFFECTIVE_SF_PORT.md) adds histogram/channel/map
  values and direct native binding checks. Complete cross-section folds, spectral
  generated-state laws and the MB replacement remain open.
- [Two-dimensional spectral functions](SPECTRAL_FUNCTION_PORT.md): native
  C12/Fe56 interpolation, external asset topology and normalized joint momentum/
  removal-energy measure. [SF1d](SPECTRAL_FUNCTION_1D_PORT.md) separately qualifies
  public probability/removal and an explicitly named public-shape projection;
  native sampler-envelope saturation is not promoted as a physics measure.
- [General SuSAv2 MEC](GENERAL_MEC_PORT.md): EM and weak contractions, target
  scaling, 22 required and 51 optional XML columns, finite-bin projections and
  standalone checks. The weak tensor uses a separately identified diagnostic
  asset because the native reader fails on the nominal file; this is not
  nominal G21 qualification. [Nieves MEC](NIEVES_MEC_PORT.md) now has direct
  density and bounded projection evidence, including an explicit signed-response
  diagnostic for a native negative region. [Optional W-map finite bins](MEC_MAP_INTEGRALS.md)
  now have native two-step derivative and refinement checks for9/19/43 live
  coordinates. Their full totals, empirical MEC and general SuSAv2 QE remain active.
- [Original Rein–Sehgal coherent pion](COHERENT_RS_PORT.md): 192 direct native
  points across all six flavors/signs, CC/NC, C12/Ar40 and modified-PCAC choices;
  three full xy totals with independent native adaptive agreement within 3.39e-10,
  all three active XML coordinates at two steps, and three interior energy
  derivatives. Fourteen tests and isolated values/JVP/VJP pass. Original scalar
  adaptive discrepancies and default Vegas remain unpromoted; BS, finite-mass
  BS, Alvarez-Ruso and Rein diffraction are separate unfinished P16 work.
- [MK free-nucleon totals and finite lepton bins](WEAK_RES_PORT.md): two E=1.5 GeV
  total operators qualify 30 XML coordinates at two steps; three explicit E=5 GeV
  bins qualify 29 coordinates at two steps. The NC supported-density integral
  uses analytic Q²min=0 and is distinct from the failing literal native NC total.
  The NoPauliBlock, MKCC/MKEM, Galster/Dipole, UseAuthorCode=false seal verifies
  262 native configurations, 13 tests and four isolated execution cases. The
  42-case total value domain covers all 14 pion channels and six flavors/signs at
  recorded energies. Nuclear composition, alternative providers, author-code
  totals/bins and cached totals remain open. A separately sealed24-bin value
  extension covers all14 pion channels, signed flavors and tau physical zeros;
  it does not expand the XML derivative domain.
- [Patton CEvNS](CEVNS_PORT.md): direct-model neutron-density moments, recoil/Q²
  measures and integrals under a tightened native numerical profile. Native
  default moment/total settings are explicitly unpromoted. Raw fixed-rule results
  report unknown numerical error; a valid input status does not certify convergence.
- [Leptonic channels](LEPTONIC_PORT.md): all six NuElectron flavors and IMD
  annihilation, including native-y and recoil-bin measures, XML derivatives and
  the distinction between full raw support and native total-provider bounds.
- [Inverse beta decay](IBD_PORT.md): SV free-target values, totals and analytic
  lepton measure with all six XML controls, KLV oxygen total-only interpolation
  and native IBD dispatch. Independent review confirms the corrected v2
  source/runtime/configuration identities; no general tune closure is claimed.

- [H3 anomaly gamma](ANOMALY_GAMMA_PORT.md): 768 native stationary-hit cases
  and the single Gw control qualify the total-only species contribution.
  The native differential placeholder is not a spectrum.
- [Common model/operator API](COMPILED_MODELS.md): SV IBD, NuElectron and H3
  adapters, explicit component sums and consumer-specific parameter sharing.
  The reviewed integration passes 28 tests and nine isolated standalone cases;
  shared-parameter VJP refinement is checked per component before summation.

The [build inventory](../../audit/full-port-execution-2026-10-31/build-availability/summary.json)
checks the same ROOT dictionary lookup used by AlgFactory: 79/90 inventoried
cross-section/dependency classes have dictionaries. The other 11 were absent in that original installed-library profile.
The subsequent [isolated optional builds](OPTIONAL_REFERENCE_BUILD.md) provide
twelve explicitly loaded dictionaries across BDM, dark neutrinos and the
event-library provider, including two derived LinkDef additions. This is a
separate reference profile; it does not change the original inventory count.
Dictionary presence alone is not concrete LoadConfig or runtime qualification. Generic driver pilots also
retain the G18 CEvNS configuration failure separately from direct Patton evidence.

The original [253-test C12 regression](../../audit/full-port-execution-2026-10-31/c12-regression-v1/summary.json)
passes in 261.87 seconds with unchanged original source/test identities. Its
runner owns the single heavy-compute lock and atomically checkpoints test items.
Family tests and native fixtures are additional, not replacements for these gates.
The final [combined new-code test run](../../audit/full-port-execution-2026-10-31/integration/new-tests-final/README.md)
passes all 112 tests in ten new files in 14.05 seconds, with no skips and verified
unchanged source identities. It is disjoint from the 253-test baseline.

[Independent core review](../../audit/full-port-execution-2026-10-31/review-core/REVIEW.md),
[nuclear/CEvNS review](../../audit/full-port-execution-2026-10-31/review-nuclear-cevns/REVIEW.md)
and [weak review](../../audit/full-port-execution-2026-10-31/review-weak/REVIEW.md)
record the reproduced findings, repairs and final source identities. The latter
checks 260 cached native receipts and all 49 active weak XML coordinates.

A [clean-environment execution check](../../audit/full-port-execution-2026-10-31/standalone-families/README.md)
passes 16 eager/JIT fixture cases across nuclear, coherent, leptonic and weak
kernels. Audit hooks reject native imports, subprocesses, library loads and
reference-tree reads; the loaded-image inventory contains no GENIE/ROOT.
[Final reference checks](../../audit/full-port-execution-2026-10-31/standalone-families/reference-identities.json)
match both reference commits, 1,149 source/config files, 47 libraries and four
build/config identities. This does not expand the declared physics domains.

`core.elastic.compile_free_elastic` consumes the standalone
[BBA07 manifest](../../config/free-elastic-bba07.json) and provides values, a selected
Jacobian and matrix-free JVP/VJP. Unknown controls, selectors, probes and targets
fail explicitly. The direct e± free-target profile is separate from native G21
hybrid dispatch: the current G21 positron/free branch resolves to SuSAv2 and
fails its process predicate. The integrated e− proton values agree with the
independent generic driver/hybrid oracle at three points.
The qualified factory requires JAX x64 and rejects implicit float32 execution.

```sh
.venv/bin/python examples/components/free_elastic.py
.venv/bin/python examples/components/free_elastic.py --neutron --positron
```

These examples use only JAX and the manifest. Their qualification remains the
recorded points/configurations, and the new wrapper has no production-throughput
claim. Existing C12 adapters and all 36 fit controls remain unchanged.
The final [isolated example receipts](../../audit/full-port-execution-2026-10-31/integration/standalone-free-elastic-final/summary.json)
check e−/proton and e+/neutron values, JVP/VJP, source identities and absence of
native imports/calls/images. Each complete cold process takes about 1.2 seconds;
this is an execution smoke check, not a throughput benchmark.

## Shared contracts (P01)

`genie_diff_scanner.core` provides immutable interaction, target, current, parameter, asset,
measure and capability metadata plus JAX-compatible numeric results. Parameter
identity includes consumer, resolved source layer, key and vector element.
Unsupported/unresolved/discrete derivative coordinates fail before AD. Varying an
asset-construction dependency requires a live builder. Qualification declarations
require a domain and receipts independently for values, gradients, projection and
performance.

`complete_total` accepts only finite valid values for every requested component.
Physical zero cannot conceal missing/unsupported physics. The C12 result adapter
preserves valid nonsmooth values while marking their derivatives undefined; the
existing implementation is unchanged. Free elastic support is an analytic delta
measure; total-only providers have no fabricated differential coordinates.

## Generic development oracle (P02 initial slice)

`reference/inclusive_oracle.cxx` constructs native drivers for explicit tune,
generator-list, probe, target and energy requests. It exports interaction strings,
root and selected hybrid registries, XML search paths, resolved XML and loaded
images. Scoped, typed overrides must exist and are applied before construction.
Each vector uses a fresh process. No skip-kinematics/free-nucleon bits are set.

Review caught that the service-level EM cut override does not update the pinned
legacy reader used by Rosenbluth and SuSAv2. The oracle now rejects any requested
cut that disagrees with that reader and records the requested/applied values.
Custom legacy cuts require an explicit compatible common-registry/overlay
profile; an unapplied override is never accepted as a physics change.

Coordinates currently supported are `Q2`, `y`, `WQ2`, `xy`, `Tlctl` and native
`total`, with explicit WQ2/xy transformations. Others fail. The pinned hybrid
forces `kPSQ2fE` on mapped free branches: conflicting requests are rejected,
not relabeled. Native zeros remain unclassified until family support checks.
Placeholders, total-only providers and dummy classes retain explicit dispositions.

The Python runner hashes request/source/library/config/asset inputs, reports
periodic progress, preserves failed attempts, atomically checkpoints completed
cases and verifies receipt/output hashes on resume. Declared dependencies are
not automatic transitive closure. Baseline runs reject ambient GXMLPATH/reweight/
particle-table overrides. Optional keys absent from registries need direct-model
fixtures or a future reviewed insertion API. The adapter does not certify dynamic
read activity or replace family-specific adapters.

The initial generic runner omitted the actual PDG catalogue directory from its
identity. [Post-review evidence](../../audit/full-port-execution-2026-10-31/oracle/post-review/checks.json)
fixes this with the native catalogues, configured candidate and ROOT fallback,
and verifies both the nominal case and rejection of an unapplied 0.2-GeV² cut.
Earlier generic receipts remain diagnostic evidence with that identity gap.

```sh
python3 scripts/build_inclusive_oracle.py
source /Users/pbarham/opt/genie-dev/setup_m5.sh
unset GXMLPATH GENIE_REWEIGHT GENIE_PDG_TABLE
.venv/bin/python scripts/run_inclusive_oracle.py REQUEST.json --output NEW_CASE_DIR
# Identical, hash-verified completed case:
.venv/bin/python scripts/run_inclusive_oracle.py REQUEST.json --output NEW_CASE_DIR --resume
```

The [pilot checks](../../audit/full-port-execution-2026-10-31/oracle/pilot-checks.json)
cover free-proton EM and muon-neutrino electron values, the hybrid measure guard,
four fresh scale-override processes at two FD steps (maximum relative error
5.21e-14), and verified resume. These are infrastructure tests, not full physics
qualification. The first enumeration predates final branch metadata and remains
historical pilot evidence; current cases carry their own identities.

Remaining P02 work: other coordinate contracts, dynamic helper/read closure,
optional-key fixtures, generic projection/refinement and remaining build profiles.
Native total integrators are exposed without asserting equivalence to all
standalone inclusive projections.

## Remaining work and exact next task

Active packages cover MK, empirical MEC, and nuclear NewQEL state folds.
[Live histogram Gaussian quadrature](NUCLEAR_HISTOGRAM_QUADRATURE.md) now has
native histograms, endpoint/mass derivatives and an independent exact-moment
review. [Empirical MEC shape](EMPIRICAL_MEC_PORT.md) is sealed separately from
its selected-QE rate normalization. MK angular and massless-NC derivative profiles
are sealed; full integrals and outgoing bins remain active.
[BSKLN](WEAK_RES_PORT.md) now has five explicit profiles with19 unique XML
controls. Legacy SPP composition and process diagnostics preserve the unresolved
advertised configuration and do not qualify a positive native no-skip density.
[Fixed-state NewQEL](NUCLEAR_QEL_COM_PORT.md) now passes
42 XML and seven geometry-coordinate checks, and its
[COM angular map](NUCLEAR_QEL_ANGLES_PORT.md) matches 972 native points.
Its [angular integral](NUCLEAR_QEL_ANGULAR_INTEGRAL_PORT.md) now has native
refinement, all42 XML and six geometry-coordinate derivative checks. Independent
review repaired a checked-wrapper status that could overstate zero-rate gradient
convergence; raw integral formulas and accepted native evidence are unchanged.
Free RS has an independent review and exact tau-knot/Omega-zero source bridges.

Root has sealed [general DIS densities](GENERAL_DIS_CROSS_SECTIONS.md):
185 native receipts, complete represented XML coordinates, shared-PDF aliases,
off-shell mass separation,13 focused tests and20 isolated execution cases.
[Two CC finite-bin pilots](GENERAL_DIS_INTEGRALS.md) also have independent
native-node, derivative and refinement evidence. Broader full totals, AGKY/HEDIS and nuclear folding remain open.
[Outgoing-lepton point projection](GENERAL_DIS_PROJECTION.md) is now sealed. The
[native total path](DIS_NATIVE_TOTAL_CONTRACT.md) sets flags that change the
integrand; its separate density now passes27-coordinate checks. Native total
refinement failed and the status observer records evaluation-cap failures,
including an inconsistent EM zero. The [first full-support CC profile](GENERAL_DIS_FULL_INTEGRALS.md) passes value/
gradient refinement and all27 XML checks, with113 verified native records and
independent review. It integrates fresh-total density; it does not certify the
native adaptive Integral result. AGKY point/finite-W checks pass; uncached/cached
KNO XML and finite-bin comparisons remain active.
None of these family slices closes a full tune.

The [task queue](../../audit/full-port-execution-2026-10-31/task-queue.json) retains
nuclear cross-section folds; DIS/HEDIS beyond C12; remaining coherent/diffractive,
leptonic/rare and exotic models; optional reference builds; dynamic configuration
and asset closure; general projections, fits and all-tune composition. All remain
in scope, including missing dictionaries in the current reference build.

Timing claims are deliberately narrow. Recorded warm conditional nuclear arrays
take about 12–20 microseconds for values and 33–78 microseconds for selected
Jacobians; the 294-point NuElectron batch takes about 5.3 microseconds. These are
kernel measurements in their receipts, not end-to-end inclusive or fit performance.
The new weak profiles have validation timings but no production-throughput claim.

The [empirical weak reweight projection](EMPIRICAL_MEC_REWEIGHT_PORT.md) is now
sealed with all four active XML controls and independent moving-Q3-limit checks.
[Normal empirical NC rate closure](EMPIRICAL_MEC_NC_PORT.md) is now sealed with
all10 XML controls and its live selected nuclear QEL children. MK outgoing-lepton point
projection is sealed; full integral/bin replay follows a moving-boundary repair.
[Checked CEvNS integration](CEVNS_INTEGRALS_PORT.md) now refines density moments
and transfer integrals separately, with explicit named-derivative acceptance.

Uncached KNO has passed96 points and all66 controls at two native FD steps.
Cached KNO is finishing its record after a final Wcut stencil-convergence check;
AGKY status closure and the complete package seal remain pending. The full-NC
DIS campaign found an exact duplicate-cut AD defect. The [repair](GENERAL_DIS_FULL_INTEGRALS.md)
passes analytic tests and saved NC/CC native derivative checks while preserving
forward nodes/weights exactly; full NC and EM continuations remain active. Bardin
and Rein–Sehgal coherent pion models are under development, not qualified tune
components. The existing C12 implementation and36 controls remain unchanged.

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

## Additional nuclear and diffraction seals

The [fixed-radius LocalFGM integral](NUCLEAR_QEL_LOCAL_PORT.md) now qualifies its
C12 nu_mu E=0.8 GeV, r=1.3 fm profile:20 native finite-difference stencils,
all42 provider and six nuclear gradient refinements, and194 verified receipts.
The [stationary nuclear QE integral](NUCLEAR_QEL_STATIONARY_PORT.md) separately
qualifies30 native states and all42 XML controls plus energy, removal energy and
interior radius at two steps. Its200 receipts, six tests and four isolated
execution cases are sealed. Neither result is a vertex or momentum average.

Stationary nuclear RES now has separate [factor and density evidence](WEAK_RES_PORT.md).
The factor seal covers156 family/table coordinate checks at two steps and11520
states in636 native configurations. The complete density seal covers58 elementary
family coordinates at two steps and576 additional domain states, with235 native
configurations. Native RS/BSKLN and MK Pauli formulas retain their distinct source
behavior. Nuclear integrals and momentum folds remain separate work.

The [Rein diffraction point profile](DIFFRACTIVE_REIN_PORT.md) qualifies192 fresh-state
H1 CC/NC states and all three XML derivatives at two steps. Its13 native requests,
six tests and isolated execution are sealed. The native stale-W history defect is
retained as a separate source finding; total/integral qualification is underway.

[The narrow cached-KNO integral](GENERAL_AGKY_KNO.md) now has its own all66-XML seal, native
value/derivative refinement and isolated execution checks. Broader bins, full
totals and tune/nuclear composition remain separate work.

[HEDIS LO density](HEDIS_PORT.md) now has a bounded all17-XML continuous-profile seal,
six discrete value profiles and four isolated operator cases. The ledger also
indexes stationary nuclear RS/BRS integrals and separate muon/tau diffraction
totals. Two [HEDIS LO finite-bin integrals](HEDIS_LO_INTEGRALS.md) now pass all17
XML controls,34 native derivative checks and isolated execution; NLO and
complete-tune closure remain open.

The [high-energy retained-removal QE profile](NUCLEAR_QEL_HIGH_ENERGY_PORT.md)
now has a separate seal: 64 native stationary states, 42 composed form-factor
gradients, five nuclear/energy gradient refinements and 18 direct native
finite-difference checks. Its two isolated execution cases reproduce the
deterministic radius-zero latent-removal expectation with physical momentum
set to zero. This does not qualify a stochastic native total or radial average.

[Independent diffraction caps](DIFFRACTIVE_REIN_CAP_BINDING.md) now have separate
muon-CC evidence for both strict cap orderings. All four coordinates pass two
derivative steps in each profile; equal-cap derivatives and general geometry
remain unqualified.

The broader [uncached KNO finite bin](GENERAL_AGKY_KNO.md) now has its own
all66-XML integral seal and independent review, with268 native vectors and the
separate isolated12-order calculation. [Berger–Sehgal non-FM coherent pion
points](COHERENT_BS_PORT.md) are also sealed across both pion-response choices,
including positive CC tau states; their total-integral work is separate.

The [stationary nuclear MK integral](WEAK_RES_PORT.md) now has a separate seal
for two C12 E=1.5 GeV profiles, all32 coordinates at two finite-difference
steps,16 domain cases and two isolated execution cases. The CC fresh-total
integrand and NC supported-density integral retain distinct contracts. Native
adaptive totals, NC literal fresh-total behavior and nuclear momentum averages
remain unqualified.

[Finite-target-mass Berger–Sehgal point densities](COHERENT_BS_FM_PORT.md)
now qualify768 states and three XML controls for both pion-response profiles.
Separately, four [non-FM Berger–Sehgal totals](COHERENT_BS_INTEGRALS.md)
qualify four XML consumers, quadrature/gradient refinement and independent
native adaptive integration. Both packages include isolated execution; neither
closes the full coherent family.

The explicit [P33 diagnostic profiles](P33_RES_PORT.md) now include three
form-factor choices with and without Pauli blocking, outgoing projections and
24 supported finite bins including tau cases. Four XML controls pass two-step
native derivative checks. The missing Default child and native undefined
low-W algebra remain explicit limitations, not successful zero predictions.

The [isolated Nieves Coulomb potential](NUCLEAR_COULOMB_PORT.md) now passes
75 values and12 two-step XML stencils against a refined native-integrand
projection. The default native quadrature differs by up to0.17218% and remains
a separate unqualified numerical profile. Full Nieves cross sections remain open.

The [Bosted–Christy response helpers](BOSTED_CHRISTY_PORT.md) now qualify141
XML coordinates,120 values and three isolated operator cases. The named Fit
profile is explicit; the missing Default child and undefined native Integral
remain documented. The free-target density has separate evidence below; nuclear layers remain open.

[APFEL massless coefficient construction](HEDIS_APFEL_CONVOLUTION.md) now has
separate continuous and literal-storage evidence:1,810 values/four native
derivative stencils,35,328 bit-identical SC scalars,11 tests and four isolated
cases. The separate operator-input comparison below extends the value evidence;
structure-function and full HEDIS NLO closure remain open.

The [Bosted–Christy free-target density](BOSTED_CHRISTY_PORT.md) now qualifies
40 p/n electron/positron states and146 XML coordinates, with four isolated
execution cases. The supported live-cut W–Q² boxes below extend this evidence;
nuclear smearing remains separate work.

The [Smith–Moniz density and momentum projection](NUCLEAR_SMITH_MONIZ_PORT.md)
now pass both43-coordinate two-step native campaigns. The96→192 projection
refinement covers all43 gradients, and84 utility cases cover target/table
choices. The seal verifies356 native receipts and exact XML namespace membership.
Full phase-space integration, thresholds and native totals remain open.

The [stationary Bosted outgoing projection](BOSTED_CHRISTY_PORT.md) now has
40 native values, a146-coordinate derivative bridge and four isolated cases.
Its GeV^-3 per unit-cosine measure uses physical geometry masses separately
from fitted PM/MP. Finite outgoing bins and moving targets remain open.

The [APFEL component operators](APFEL_ZM_OPERATORS.md) now match68,040
native binary32 numerical values across45 configurations. Nonzero entries
match bitwise;4,068 signed-zero differences are retained explicitly. Four
tests and four isolated continuous AD self-consistency cases pass. Coefficient
inputs are supplied, so this does not qualify native derivatives or an NLO
structure function.

The [Bosted supported W–Q² boxes](BOSTED_CHRISTY_PORT.md) now qualify all146
XML controls, including four moving cuts, for the declared E10 p/n boxes.
Independent native adaptive values agree within2.74e-11. Five tests and two
isolated cases pass; arbitrary boxes and native `Integral` remain unqualified.

The [Smith–Moniz transfer bounds](NUCLEAR_SMITH_MONIZ_PORT.md) now qualify216
regular fixed-Q² intervals and48 empty cases, with two-step derivatives for
nine low-level and three selected XML coordinates. Global Q² limits,
thresholds and full totals remain separate unfinished work.

The [supplied-input APFEL SF algebra](HEDIS_APFEL_STRUCTURE_FUNCTIONS.md)
now has1,722 rotation,240 contraction and4,672 accessor scalar value checks,
164 derivative checks, five tests and six isolated execution cases. The
independent saved-result review reproduces the accepted checks and preserved
finer-stencil failure. Whole generated NLO structure functions remain under
validation and are excluded from this helper seal.

The [finite-mass Berger–Sehgal bounded totals](COHERENT_BS_FM_INTEGRALS.md)
now qualify four E3 C12 muon-neutrino profiles across CC/NC and both pion
responses. All five XML controls pass two native derivative steps, with
independent adaptive checks and four isolated cases. Earlier coarse/refinement
and adaptive-cap failures remain preserved; other domains and literal native
default totals are not qualified by these fixtures.

The [Smith–Moniz regular Q² overlap](NUCLEAR_SMITH_MONIZ_PORT.md) now
qualifies144 native bounds across three targets, six flavors and two energies.
All eleven numeric/selected-XML coordinates pass two-step checks with unchanged
endpoint topology. Four tests and the isolated twelve-fixture proof pass. The
failed larger mass stencil remains preserved; threshold/fallback behavior and
full totals remain outside this certificate.

The [Alvarez–Ruso nuclear and pion-distortion dependencies](COHERENT_AR_PORT.md)
now qualify144 scalar values and48 real coordinate-derivative comparisons,
with five tests and four isolated fixtures. The corrected Gaussian-rule
normalization preserves the failed attempt and reuses its exact native rows.
Full currents, densities and integrals remain separate work.

The [Bosted nuclear helpers](BOSTED_CHRISTY_NUCLEAR_PORT.md) now qualify336
native scalar values and all191 represented XML coordinates at two derivative
steps, with five tests and four isolated helper groups. This certificate uses
positive ion-map keys; full nuclear densities and integrals continue separately.

The [Alvarez–Ruso direct current](COHERENT_AR_CURRENT_PORT.md) now qualifies
four C12 points and20 scalar coordinate-derivative comparisons, with four tests
and two isolated proofs. This uses the current-state wavefunction profile;
native cache history, the Interaction wrapper and integrals remain separate.

The [high-energy Born helpers](HE_BORN_PORT.md) now qualify324 scalar values
and four kinematic/mass derivative columns at two steps, with three tests and
an isolated36-state proof. Radiative densities and integrals remain separate.

The [Bosted nuclear density](BOSTED_CHRISTY_NUCLEAR_PORT.md) now qualifies96
nominal values and all208 represented XML coordinates at two steps, with three
tests and three isolated groups. The positive-ion-key domain remains explicit;
projection, integration and default-tune routing continue separately.

The [live massless HEDIS NLO graph](HEDIS_NLO_DENSITY.md) now has a bounded
combined SF/density seal: literal nominal values with undefined rounded-map
gradients, and separate continuous-reference checks for16 SF and17 density
coordinates. Six tests and14 isolated cases pass. Original tiny-component
failures and the observer-order erratum remain preserved. Massive schemes,
finite integrals, totals and complete tunes are still unfinished.

The [Alvarez–Ruso Interaction wrapper](COHERENT_AR_WRAPPER_PORT.md) now has
17 native points, exact prepared-current derivative bridges, a native azimuth
check and two isolated execution proofs. Its polar projection remains active.

The [Bosted nuclear outgoing projection](BOSTED_CHRISTY_NUCLEAR_PORT.md) now
qualifies96 values and all208 represented XML coordinates at two steps, with
three isolated cases. Finite-bin integrals continue separately.

The [regular Smith–Moniz equation threshold](NUCLEAR_SMITH_MONIZ_THRESHOLD_PORT.md)
and [finite Q² bins](NUCLEAR_SMITH_MONIZ_INTEGRALS_PORT.md) now have separate
seals, including13 and48 derivative coordinates respectively. Their default
native numerical thresholds and unrestricted totals remain outside those scopes.

The [Nieves fixed-state calculation](NUCLEAR_NIEVES_PORT.md) now qualifies
all42 represented XML controls with RPA and Coulomb disabled. The separately
sealed [RPA helpers](NUCLEAR_NIEVES_RPA_PORT.md) cover12 input derivatives;
RPA-on composition and nuclear averaging remain active work.

The [Alvarez–Ruso outgoing projection](COHERENT_AR_PROJECTION_PORT.md) passes
three coordinate derivatives, polar-rule refinement and isolated forward/reverse
execution at its two recorded CC/NC points. Full bins and totals remain open.

The [GLRES/HENuEl radiative densities](HE_LEPTON_PORT.md) now have a bounded
seal for all eleven generated channels: 1,188 nominal values, 396 C12 derivative
points and 74 two-step native checks. Three isolated groups cover every channel.
Open-square support, fixed Born constants and locally zero Wmin point partials
remain explicit; projections, photon channels and full totals are separate.

The [live massless NLO finite-bin profile](HEDIS_NLO_INTEGRALS.md) now qualifies
all 17 XML controls plus energy and four bin edges at two native steps. Native
unsplit adaptive integration agrees within 2.09e-10; 12→20 refinement and two
isolated 22-coordinate proofs pass. The failed 8→12 rule remains preserved.
Both new seals passed independent saved-result reviews. Complete nominal and
full-XML tunes remain unqualified.

The [MAID RS helicity provider](MAID_RS_PORT.md) now has six bounded proton/
neutron configurations, 1,296 native points and all five scalar coordinates
at two native steps. Four tests and six isolated JVP/VJP proofs pass. This
provider seal does not qualify the ongoing ordinary MAID or RS density,
projection and total calculations.

The [slow-rescaling charm density](CHARM_SLOW_PORT.md) now qualifies800 nominal
values and all3/7 XML coordinates in its two PDF profiles. Twenty two-step
native derivative checks and two isolated proofs pass; the independent review
includes the fixed PDF-topology asset. Integrals and nuclear folding stay open.

Nieves fixed-state evidence now additionally covers the
[RPA-on/Coulomb-off profile](../../audit/full-port-execution-2026-10-31/nuclear-nieves/medium-seal-v1/seal.json),
with all42 XML controls and an isolated72-state JVP/VJP proof, and
[864 Coulomb/Qvalue value states](../../audit/full-port-execution-2026-10-31/nuclear-nieves/coulomb-values-seal-v1/seal.json).
The latter distinguishes the default native potential from the independently
refined potential; their sampled density difference reaches0.4503%. Signed
negative responses retain UNQUALIFIED status. No full nuclear average or total
is promoted by either slice.

The [three named MAID RSOriginal-BW profiles](MAID_RS_BW_PORT.md) now qualify
312 native values and the three BW normalization-width controls in fixed Simpson
count and mesh cells. Eighteen two-step comparisons, three focused tests and six
isolated execution proofs pass. This bounded slice does not qualify the full
431/95 consumer maps, projections, totals or a complete MAID tune.

The [bounded dark-electron density](DARK_ELECTRON_PORT.md) now qualifies both
fermion/scalar modes and all six XML controls. Its 768-value domain retains 324
negative native responses as unqualified diagnostics. Native derivatives, four
tests and two isolated proofs pass; integrals, PDG-mass controls and full dark
tunes remain separate work.

The [Nieves fixed-state Coulomb qualification](NUCLEAR_NIEVES_COULOMB_QUALIFICATION.md)
adds all 46 XML controls and radius with 94 native checks, plus six isolated
execution groups. The converged-potential profile remains distinct from native
default-vcr numerical gradients; nuclear averaging and totals stay open.

The [SuSAv2 config1 profile](QEL_SUSAV2_GENERAL_PORT.md) now has a bounded
density and finite-bin seal, with independent review. The explicit optional
Kinematics registry controls the tested EM cut; the earlier ineffective-cut
claim is withdrawn and preserved in the evidence. Eight tests and four isolated
proofs pass. CRPA/HF/hybrid profiles and total-domain integration continue.

The [HE inner n2 projection](HE_LEPTON_PORT.md) now has an independently reviewed
seal for all eleven channels: 110 C12 states, 52 native derivative checks,
independent adaptive integration and three isolated execution groups. Exact
amplitude-zero panels and the rounded n2=1 value extension are explicit.
The repaired outer pilot passes three cases; full outer qualification continues.

The [Bertuzzo dark-neutrino density](DARK_NEUTRINO_PORT.md) now qualifies324
values and all eight common XML controls in two explicit four-element mixing
profiles. Three tests and two isolated proofs pass; the native three-element
configuration issue and independent mass-consumer variations remain explicit.

The [dark-electron finite/native-YLim integrals](DARK_ELECTRON_PORT.md) now
qualify all six XML controls, energy and finite endpoints at32 states. All36
native derivative checks and two isolated proofs pass. Both new packages have
independent saved-result reviews; full dark-tune closure remains unfinished.

The [microscopic QE point slice](QEL_CRPA_HYBRID_PORT.md) now qualifies all nine
named config2–10 profiles, with 432 values, 36 native derivative checks and nine
isolated proofs. Other configurations, finite bins and total domains continue.

The [literal free RS EM density](RS_EM_PORT.md) now covers 684 values, all13
resolved model controls and two isolated proofs. Its fixed Simpson mesh/count
contract is explicit; full MAID fallback composition remains separate.

The [native dispatch wrappers](NATIVE_DISPATCH_PORT.md) now pass independent
review for 68 states, 408 outputs and four continuous coordinates using actual
native Norm/Linear/Hybrid wrappers with instrumented children. Physical child
composition and complete nominal/full-XML tunes remain unfinished.

The [MAID regular P33 total](MAID_REGULAR_TOTAL_PORT.md) now qualifies all36
selected XML controls for its two recorded free-nucleon E4 states, with independent
adaptive values, 72 derivative checks and two isolated proofs. Full resonance
sums, native cached totals, massive flavors and RS alternatives stay separate.

The [Smith–Moniz occupation derivative bridge](../../audit/full-port-execution-2026-10-31/nuclear-smith-moniz/occupation-ad-bridge-v2/result.json)
retains the exact native forward expression and evaluates its analytic derivative
without exponential overflow. Existing point and finite-bin derivatives were
replayed from saved evidence; fresh full-total derivatives continue.

Developing HE outer and dark-neutrino integral pilots passed independent native
adaptive comparisons. Their broader derivatives and isolated execution remain
active requirements; the pilots do not qualify full models or tunes.

The [microscopic QE finite-bin slice](QEL_CRPA_INTEGRALS_PORT.md) now qualifies
two recorded CRPA/HF-hybrid weak bins and all13 selected XML coordinates,
with independent native integration,26 derivative checks and two isolated proofs.
The failed broader box remains unqualified.

The [DirectAS-RSOriginal MAID density](MAID_RS_DENSITY_PORT.md) now qualifies
480 native values and all92 resolved XML controls at its recorded interior
points, with two isolated proofs and independent saved-result review. Other
RS profiles, projections, nuclear motion and full tune closure remain active.

The [Bosted nuclear regular-box integrals](BOSTED_CHRISTY_NUCLEAR_PORT.md) now
qualify three recorded D/C12/Ar40 cases and all208 XML controls. Independent
adaptive values,416 derivative checks and three isolated operator proofs pass,
with a separate saved-result review. Native Integral remains undefined in this
implementation; the finite-box certificate does not invent that observable.

The [SuSAv2 rectangle total-domain slice](QEL_TENSOR_TOTALS_PORT.md) now
qualifies its two recorded Ar40 weak/EM states and16 selected XML occurrences.
The32 native derivative checks and two isolated proofs passed independent
review. This deterministic integral remains distinct from native stochastic
integrators and their cache histories.

The [actual fresh dark-electron totals](DARK_ELECTRON_PORT.md) now have an
independently reviewed seal for32 C12 states, all six XML controls and energy.
All28 derivative checks and two isolated proofs pass; the native Interaction
copy drops the incoming free-electron bit, which the new wrapper preserves.
PDG-mass derivatives, near-threshold limits and full dark tunes remain separate.

The [ordinary dark-neutrino integrals](DARK_NEUTRINO_PORT.md) now qualify32
recorded full-range/finite-bin states and all11 XML/energy/endpoint coordinates.
All44 native derivative checks and two isolated proofs passed independent
review. Coarse-stencil and cancelled-dot failures remain recorded; the actual
skip-check native total and distinct mass consumers have separate work.

The [microscopic QE rectangle total-domain slice](QEL_TENSOR_TOTALS_PORT.md)
now adds its recorded CRPA Ca40 and HF-hybrid Ar40 profiles, with all15 selected
XML occurrences,30 native derivative checks and two isolated proofs independently
reviewed. The earlier HF cap failure remains preserved and outside the seal.

The [Kovalenko charm density](CHARM_KOVALENKO_PORT.md) now qualifies24 recorded
C12 states and all6/10 XML controls in its two PDF profiles. All32 native
derivative checks, five tests and two isolated proofs passed independent
review. This preserves the literal native QAG prescription; it does not certify
PDF-integral convergence, nuclear motion or full charm totals.

The [Pais strange density](STRANGE_PAIS_PORT.md) now qualifies1,305 recorded
states and all43 XML controls for its BBA07/Dipole profile. All86 native
derivative checks and three isolated proofs passed independent review. The
threshold-only native density, its selected species count and the limits of
the saved operator evidence remain explicit; nuclear motion and totals continue.

The [Ahrens dark-elastic free density](DARK_ELASTIC_PORT.md) now qualifies320
ordinary native values and all20 owning XML controls. All80 derivative checks,
five tests and two isolated proofs with saved operator arrays passed independent
review. Nuclear suppression, PDG-mass derivatives and totals remain separate.

The [Bosted charged-lepton point/projection extension](BOSTED_CHRISTY_CHARGED_PORT.md)
now covers384 native pairs across electron, muon and tau probes. Its matched-state
transport of146/208 XML controls and five isolated proofs passed independent
review; finite bins and mass derivatives retain their earlier scopes.

The [Nieves Fermi-table dependency](NUCLEAR_NIEVES_FERMI_PORT.md) now qualifies
288 pilot values and six selected table cells plus radius in both Default/SuSA
profiles. All28 derivative checks and six isolated proofs passed independent
review. Full nuclear cross sections and averages continue separately.

The [linear microscopic QE hybrids](QEL_CRPA_HYBRID_PORT.md) now add four
recorded Blend-Mode=1 profiles, 44 XML coordinate occurrences and 88 native
derivative checks. Their 180 native vectors and four isolated proofs passed
independent review; arbitrary blend topology, bins and totals remain separate.

The [RS-provider MAID fresh P33 total](MAID_RS_REGULAR_TOTAL_PORT.md) now qualifies
the recorded DirectAS-RSOriginal free-p/electron and free-n/positron E4 states.
All 20 selected XML controls, 40 derivative checks, adaptive comparisons and
two isolated proofs passed independent review. Other selectors and the literal
native cached total retain separate scope.

The [literal dark-neutrino Default total](DARK_NEUTRINO_PORT.md) now has a seal
for 32 states and all 9/11 shared or separate mass-consumer coordinates. All
80 derivative checks and four isolated proofs passed independent review. The
93-call native numerical procedure is qualified within this recorded domain;
integral convergence and error-estimator equivalence are explicitly unqualified.

The [slow-rescaling charm finite bins](CHARM_SLOW_PORT.md) now qualify four
recorded C12 integrals across GRV98LO/BYPDF, including all XML controls, energy
and four moving edges. All 40 derivative checks, value/gradient refinement,
independent adaptive comparisons and two isolated proofs passed the recorded
gates and review. The native total and broader nuclear/flavor domains remain open.

The [stationary nuclear RS-provider MAID density](MAID_RS_NUCLEAR_PORT.md)
adds 1,440 native values and a reviewed species-count transport of all 92
matched elementary XML controls, plus ten fresh nuclear derivative checks.
Two actual nuclear isolated proofs pass. Nuclear motion, Pauli effects and
full nuclear integrals remain separate.

The [free RS-provider MAID outgoing projection](MAID_RS_PROJECTION_PORT.md)
adds 800 native values and all 92 matched DirectAS XML controls. Independent
review closes the earlier fixture-linkage finding by binding the immutable
elementary evidence, four new native vectors and both isolated proofs.
Other selectors' XML controls, finite bins and mass derivatives remain open.

The [selected empirical-MEC total composition](EMPIRICAL_MEC_TENSOR_PORT.md)
now qualifies its two Ar40 E=.3 CC/EM profiles with the actual deterministic
SuSAv2 child. All 22 parent/child coordinate occurrences and 44 native checks
pass independent review. The two isolated proofs verify directional JVP and
VJP products against the saved full gradients; they do not export separate
VJP components. Literal stochastic/cached child totals and tunes remain open.

The [bounded Smith–Moniz total](NUCLEAR_SMITH_MONIZ_TOTAL_PORT.md) now qualifies
the recorded C12 E8 muon-sign pair. All 46 pure partials refine, eight coordinates
have 16 direct native integrated checks, and the remaining form-factor/model
controls retain an explicit conditional composition proof. Both isolated
all-coordinate proofs passed independent review; the native Default integral
and other support domains remain separate.

The [ordinary coherent-photon density](PHOTON_COHERENT_PORT.md) now qualifies
216 signed-flavor values and four energy/chart derivatives at nine positive-probe
states. Its native Born helpers, eight derivative checks, five tests and isolated
raw operator proof passed independent review. It has no owning continuous XML
controls; finite integrals, constants variations and full tunes remain open.

The [ordinary dark-DIS density](DARK_DIS_PORT.md) now qualifies 288 native values
and all 28 XML controls at each of two recorded chiral profiles. All 112 native
derivative checks and both full raw operator proofs passed independent review.
Nuclear motion, broad masses/providers, finite observables and tunes remain open.

The [ordinary Default MAID density](MAID_DEFAULT_DENSITY_PORT.md) now qualifies
480 values and 380 regular XML controls, with 760 derivative checks and two
all-coordinate isolated proofs. The 48 provider-availability boundary controls
remain excluded, and the actual G21_11m namespace is explicit.

The [stationary nuclear MAID outgoing projection](MAID_NUCLEAR_PROJECTION_PORT.md)
adds 3,000 values and the first RS profile's conditional all-92 XML transport,
with ten fresh nuclear checks and two actual nuclear isolated proofs.
The [expanded microscopic QE finite bins](QEL_CRPA_INTEGRALS_PORT.md) add three
HF/linear/blend profiles, all 17 selected XML occurrences and 34 native checks.
Both packages passed independent review within their recorded domains.

The [deterministic high-energy full-chart integrals](HE_LEPTON_PORT.md) now
qualify all 11 recorded channels, 15 energy/Wmin coordinate occurrences and
30 native derivative checks. Both quadrature refinements and three isolated
groups with all raw operators passed independent review. Fixed constants,
one energy per channel and the distinction from native stochastic totals remain
explicit; the earlier cap and coarse-stencil failures are preserved.

The [combined microscopic QE point profiles](QEL_CRPA_HYBRID_PORT.md) now
include all nine named profiles and four recorded linear variants: 133 XML
coordinate occurrences, 266 derivative checks, 563 native vectors and 13
isolated proofs. Independent review verifies the seven-profile continuation
and the exact inactive other-target columns in its reused Ca40 proofs. Arbitrary
blend topology and complete tune closure remain open.

The [ordinary MAID outgoing projection](MAID_DEFAULT_PROJECTION_PORT.md)
now adds 3,668 values across seven profiles, with all 380 regular Default XML
controls and two actual all-coordinate operator proofs independently reviewed.
The [three additional RS-provider MAID densities](MAID_RS_DENSITY_PORT.md)
also passed review: 1,440 values, 552 derivative checks and six full-92 proofs.
Other-profile XML and observable scopes remain explicit in each package.

The [optional averaged Nieves tensor helper](NUCLEAR_NIEVES_AVERAGED_PORT.md)
now has independent review of all 45 controls, 90 derivative checks and four
all-coordinate isolated groups. This is a dependency qualification; physical
nuclear-state averages and totals retain their separate requirements.

The [AR coherent finite-lepton bins](COHERENT_AR_INTEGRALS_PORT.md) now qualify
the two recorded C12 E1 CC/NC bins and all five energy/bin coordinates. Value
and gradient refinement, 20 native derivative checks and both full operator
proofs passed independent review. Earlier failed coarse rules remain recorded;
full totals and arbitrary-bin/flavor coverage are still open.

The [ordinary photon-resonance density](PHOTON_RESONANCE_PORT.md) now qualifies
2,304 density values and 36,000 spline probes over the twelve exact external
SF assets. All three XML controls plus energy/chart derivatives at 24 C12 states
and the isolated full operator proof passed independent review. Broad species
transport and locally inactive cuts are explicit; active-cut integrals and full
tunes retain separate qualification requirements.

The [regular PhotonRES finite bins](PHOTON_RESONANCE_PORT.md) now qualify
two active-cut profiles, all eight coordinates per bin and 32 native derivative
checks. Both full operator proofs and native adaptive comparisons passed review.
The [stationary Nieves angular integral](NUCLEAR_NIEVES_STATIONARY_PORT.md)
also passed review for its two nominal 46-coordinate neighborhoods; the
selected Fermi cells are locally inactive and the earlier crossing failure
remains recorded. Nuclear averaging and full tune closure remain separate.

The [stationary nuclear MAID P33 fresh totals](MAID_NUCLEAR_REGULAR_TOTAL_PORT.md)
qualify two target states and all 20 selected XML controls after independent
review. The [ordinary Default nuclear MAID density](MAID_NUCLEAR_PORT.md)
also passed review of all 380 regular XML controls, ten fresh nuclear checks
and both full operators. Target counts and provider-availability exclusions
remain explicit; neither package qualifies a moving-target nuclear average.

The [ordinary single-kaon densities](STRANGE_KAON_PORT.md) now qualify all
three reactions, 5,184 values and all six owning XML controls at the recorded
C12 states. All 36 derivative checks and three full operators passed review.
Outgoing projections, bins and full totals remain separate.

The [physical RES child composition](RES_LINEAR_COMPOSITION_PORT.md) now has
independent review of all 47 coordinate occurrences, 94 native checks and both
complete operators. Its shared Breit-Wigner width bindings reflect the native
cache and are explicit in the recipe. The
[AR full-support geometry](COHERENT_AR_TOTALS_PORT.md) is independently
checked as a dependency only; it does not qualify a full cross section.

The [ordinary Default nuclear MAID outgoing projection](MAID_NUCLEAR_PROJECTION_PORT.md)
also passed review for all 380 regular XML controls, inherited and fresh nuclear
checks, and both actual nuclear full operators. The 48 provider-availability
coordinates remain excluded from that regular derivative domain.

The [three additional RS-provider MAID P33 fresh totals](MAID_RS_REGULAR_TOTAL_PORT.md)
passed independent review: 60 XML coordinate occurrences, 120 native derivative
checks, twelve adaptive comparisons and six full operators. All four named RS
profiles now have these bounded E4 totals; cached native integrals remain open.
The [empirical MEC pair/flavor extension](EMPIRICAL_MEC_TENSOR_PORT.md) adds
21 reviewed values, including ten physical zeros, with no new derivative or
standalone-domain claim.

The [massive ordinary MAID P33 totals](MAID_REGULAR_TOTAL_PORT.md) now have
independent review for the recorded proton/muon and neutron/antitau states:
36 XML controls, 72 derivative checks and two full operators. The
[two full RSOriginal-width MAID density profiles](MAID_RS_BW_PORT.md)
also passed review of 190 coordinate occurrences, 380 native checks and four
full operators. Exact native normalization cells remain part of that contract.

The [fresh full-scope route audit](../../audit/full-port-execution-2026-10-31/closure-gap-refresh-v2/REPORT.md)
rechecks 55 source candidates, 86 registry exports and 42 default algorithm/configuration
pairs. The 69 unresolved declarative graphs remain distinct from runtime
construction failures. Its first executable tune-composition route is the
default GVLE18 list for antielectron-neutrinos on free hydrogen at three
recorded energies, with seven active consumer coordinates. That bounded
profile is being implemented; global nominal/full-XML tune lists remain empty.

## Reviewed campaigns and constrained continuation (2026-11-01)

Six saved campaigns are now accepted in their declared profiles: nuclear Ahrens, single-kaon outgoing, synthetic EvtLib, stationary Nieves RPA, physical RES totals and MAID fallback. See the [scope, original gates and exclusions](REVIEWED_CAMPAIGNS_2026_11_01.md) and [acceptance record](../../audit/resume-tranche-2026-11-01/reviewed-profiles-seal.json). All full-class/full-tune completion flags remain unchanged. The active bounded continuation is GVLE free-H Default-list composition; agent concurrency is capped at two subagents with Sol/Luna routing.

### First accepted bounded default-list tune profile

[GVLE18 Default free-H anti-nue totals](TUNE_GVLE_FREE_H_PORT.md) now pass actual native channel enumeration, component/sum values, all seven consumer-specific XML derivatives at two step sizes, quadrature/Jacobian refinement and isolated eager/JIT/JVP/full-VJP checks. The profile is limited to H1 at 0.005, 0.02 and 0.08 GeV. The [acceptance record](../../audit/resume-tranche-2026-11-01/gvle-profile-acceptance.json) is stored separately from the empty global tune qualification lists. This completes the constrained continuation tranche; further scope remains in the task queue.


## GVLE free-H flavor tranche, 2026-11-02

The [flavor report](TUNE_GVLE_FLAVORS_PORT.md) and [independent acceptance](../../audit/gvle-flavors-tranche-2026-11-02/profile-acceptance.json) add three bounded total profiles (+12,+14,+16) and recheck the unchanged -12 recipe. All use GVLE18_01a_00_000/Default, H1 and E=0.005,0.02,0.08 GeV. Fifty-four supported native configurations, twenty finite-difference checks, ten inactive-control perturbations and sixteen isolated operator processes pass. Two additional native configurations establish the -14/-16 invalid-domain dispositions; their required IBD rows remain UNSUPPORTED and the production totals remain NaN. Seven targeted tests pass. The prior profile seals and C12 code/gates are unchanged. The ledger has four distinct accepted bounded tune profiles, zero globally qualified tunes, and the full retained backlog. This tranche used one fresh Sol agent.


## Continuous campaign resumed, 2026-11-02

The user authorized continuing through the full retained backlog until interruption, with at most two Sol/Luna subagents. Milestones still require source and saved-result review, and unchanged acceptance gates. [Legacy SPP source/receipt review](RES_SPP_NATIVE_DISPOSITION.md) verifies the unresolved native configuration and routing; it grants no physical-model qualification. The [nuclear radial resume review](NUCLEAR_QEL_RADIAL_RESUME_REVIEW.md) verifies396 completednodes and preserves the interrupted node before exact continuation. That fullaverage is still incomplete. Flux/target-mixture observables and bounded dark-DIS finite-bin integration are active independent packages.


### Flux and target-number mixture interface accepted

The [observable report](FLUX_MIXTURE_OBSERVABLES.md) records 5native configurations/480rows, both physics finite-difference steps, all5 experimental-weight derivatives and order8/16 refinement for normalized H/C mixtures, zero-C abundance and unnormalized exposure. Four guarded standalone processes cover the total and two recoil bins with full6-coordinate operators; independent exact energy moments verify the bins. Twenty-one targeted tests pass. This closes the bounded fixed-break CompiledModel observable milestone, while preserving the open multi-component/moving-threshold/full-tune obligations.


### Ordinary dark-DIS finite-bin profiles accepted

The [finite-bin report](DARK_DIS_INTEGRALS_PORT.md) records Velocity0p/Velocity2n selected-hit C12 contributions at20GeV in W[1.4,1.8]/Q2[.5,1.2]. Independent review verifies226native configurations,6,314,780density rows and112two-step checks across28XML coordinates. A closed-form measure check covers every saved rule. The status-only finite-sum guard preserves validated finite values and derivatives bit-for-bit;10focused tests pass. Canonical compressed artifacts retain the science without duplicating raw attempts. These separate profiles do not establish a summed p+n total or full tune.


### Full-support coherent-photon projection accepted

The [PhotonCOH report](PHOTON_COHERENT_INTEGRALS.md) records the C12,+14,100TeV full native chart integral and log-energy derivative. Exact exponential form-factor algebra, a positive-invariant propagator map and a squared threshold coordinate resolve numerical overflow/cancellation and endpoint structure without removing support or changing the density. Independent native-geometry reweighting verifies all516096rows and both FD steps; fresh temporary-home isolated operators pass. All13tests and unchanged refinement gates pass. No owning stochastic Integral, broader profile or full tune is promoted.


### General named SuSAv2 QE compiled adapter accepted

The [common adapter](COMPILED_SUSAV2_QE.md) exposes values, full Jacobians and matrix-free products for eight saved point and two guard-bin profiles. A separate raw accessor retains original qualification statuses. Strict manifests preserve selected hit-species units, all active XML identities, proton-record aliases and exact tensor hashes. Independent readback checks38sealed native derivative comparisons;16tests,10isolated operator profiles and3direct unwrapped value proofs pass. No native science was repeated and no native domain or tune qualification was widened.


### Component-first flux observable accepted

The [component-flux interface](COMPONENT_FLUX_MIXTURES.md) accepts declared CompiledSum children and checks each actual leaf, its unweighted flux-hat moments and derivatives before experimental weights or channel sums. The explicit H1 recipe preserves one-proton-per-H1 normalization and native child clamps/cuts. Independent NumPy readback checks29native configurations/1711energy rows, all7XML controls at2steps, and4experimental derivatives in normalized/exposure measures. All25tests and5guarded operator modes pass. Numerical/physical recipe qualification remains bounded and full tune lists stay empty.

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

The subsequent [momentum measure diagnosis](../../audit/continuous-campaign-2026-11-02/radial-momentum-source-review/REPORT.md)
passes p32/p64 piecewise moments and removal tangents through degree 63 in
1.4053 seconds, with zero cross-section calls. The original response derivative
gap remained unresolved at that checkpoint; the two-order response/transport
decomposition has since completed as described above. No nuclear-gradient or
tune qualification changes.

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
