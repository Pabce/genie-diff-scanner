# Heading 8 form factors and elastic QE

Original heading 8 remains open. The [campaign matrix](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/ACCEPTANCE_MATRIX.md) tracks the provider, reaction, observable and review gates.

## Fixed-state nuclear Rosenbluth and Ahrens

`compile_model` accepts the ordinary Rosenbluth and Ahrens algorithm identities with `state_representation: hit_four_vector`. The lab beam is along +z. Rows carry lab beam energy, the hit nucleon's four-vector as `px, py, pz, E`, and the hit radius in fm. Input columns append Q² for `dSigma_dQ2`, two Q² edges for `Q2_bin`, or two outgoing energy edges for `lepton_energy_bin`. The checked interfaces use GeV units and retain the hit species multiplicity.

The elementary contractions use the PDG hit mass, while phase space and analytic nuclear suppression use the invariant mass of the supplied four-vector. The suppression path is fixed by the native deuterium special case, the global nuclear model's empty-target type and the Default Fermi table. An explicit relative asset path and verified hash are required for deuterium and Fermi-table branches.

A fixed-state table-suppression manifest may bind its verified Default Fermi cell through the `FermiMomentumTableCoordinate` selector. The named parameter begins at the selected native isotope and hit-species value. The checked operators evaluate that value live and report a derivative boundary at the analytic suppression topology contacts.

The assume-free bit removes suppression and multiplicity in the differential call. In Rosenbluth it also bypasses the EM scale. The owning `QELXSec::Integral` clones the interaction through a copy method that omits the bit. An explicit `total` request preserves that native behavior and uses a deterministic support split. A `support_split_total` integrates the supplied differential profile, including its assume-free choice. The native GSL solver and the standalone quadrature have separate numerical tolerances.

For the G21 fixture the CMC-level common XML lacks the `Kinematics` set and the runtime uses the 0.02 GeV² fallback. The adapter also represents a resolved `Kinematics` branch with a live XML cutoff. The projected energy-bin integral intersects native Q² support with exact recoil geometry and uses uniform azimuth around the incident beam in the COM frame. The massive EM native Q² limit and exact recoil support differ slightly.

The fixed-state native pilot covers 80 calculations across C12, Ar40, deuterium and N15. The largest relative differences are 2.67e−15 for points and 4.82e−5 for totals. It checks default LocalFGM-type suppression, a diagnostic Fermi-table selection, a Rosenbluth transverse-enhancement consumer configuration and explicit assume-free state bits. The first factory-owned transverse-enhancement diagnostic wrote all rows and then segfaulted at teardown. The read-only observer flushes and closes the output before exiting in this configuration. The native model's cleanup defect remains visible in the saved failed attempt.

The native event chain uses a different measure. FermiMover sets the hit four-vector before the kinematic generator draws Q² conditionally at that state using the assume-free bit. Later Pauli blocking and retry logic can change the accepted sample. A deterministic, fixed-state rate projection does not establish the generated inclusive distribution.

`compile_model` also accepts `state_representation: fermi_mover` with the explicit `generated_state_total`, `dSigma_dEprime`, `lepton_energy_bin` and `lepton_energy_angle_bin` observables. The declaration resolves the initial-state child, global suppression selection and named Fermi assets before tracing. The initial momentum/removal, vertex and FermiMover binding laws determine the lab hit four-vector. Optional explicit final-state Pauli blocking applies only to an unsuppressed elementary rate and leaves each blocked contribution at zero without renormalization. The fold has a paired-rule numerical value check. Selected XML operators are available through the paired rule. The generated total admits the EM cutoff with analytic orientation support. The generated energy–angle bin also differentiates its transfer floor. The fixed outgoing-energy density splits the polar rule at the lab energy envelope and transfer-floor contacts. For ground-remnant BR states an additional momentum partition resolves the recoil mass shell at the absolute lab transfer endpoints and the recoil-energy opening. Moving-hit energy/angle rectangles use affine Q² boundary contacts for massless NC and a quartic envelope intersection for massive EM. The collinear massive case uses a quadratic. Independent direct-Q² and lab-reconstruction checks cover selected fixtures. The [generated EM cutoff density check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-em-cutoff-energy-density-receipt.json) qualifies both cutoff slopes and the standalone operators. [The projected spectral medium and massive BR finite-bin checks](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/PROJECTED_MEDIUM_AND_MASSIVE_BINS.md) qualify named recoil Pauli, local recoil Pauli and local analytic suppression for the C12 SF2D E′ density, plus the kinetic BR energy and energy–angle bins for a massive muon. Each fixture passed an independent linked rate, two signed steps per selected source coordinate and the checked public products.

For a selected spectral child, `fold.spectral_history: native_prior` adds
`prior_px_GeV`, `prior_py_GeV`, `prior_pz_GeV` and `prior_removal_GeV` after
the observable's ordinary coordinates. After all native proposals are
exhausted, the one-call model retains the supplied four values and applies
the same FermiMover binding and response. A target missing its native
spectral table resets both momentum and removal to zero and uses that
deterministic state. The default supported-target spectral projection
conditions on successful generation.
[Source semantics and qualification status](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/SPECTRAL_HISTORY.md)


The [native generated-state BR checks](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-br-elastic-receipt.json) use independently observed C12 histogram weights, a separately evaluated PDG remnant energy and 1,140 linked fixed-state integrals across nominal and perturbed configurations. The Ahrens nominal and Rosenbluth transverse-enhancement tail folds agree with the tightened native reference within 1.69e−10 relative at the fine rules. The two checked XML coordinates have maximum scaled derivative error 1.17e−8. These fixtures use SuSA for generated BR momentum and Default for analytic suppression. An earlier nominal Ahrens comparison used Default in both roles and was superseded after a same-node test exposed the mismatch.

Two [on-shell generated spectral checks](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-spectral-elastic-receipt.json) cover the accepted SF1d law with Ahrens and the 2D spectral law with Rosenbluth transverse enhancement. The original joint momentum/removal law reduces exactly to its momentum marginal for the on-shell SF2D response. Fine relative differences are 7.12e−12 and 7.89e−11, respectively.

The [EffectiveSF generated Ahrens check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-effective-elastic-receipt.json) keeps both native initial channels. The refined comparison uses 12,096 fixed-state native integrals over the 24/48 momentum-node rules. At the fine rule the relative nominal difference is 3.01e−8. The two-step `QEL-Ma` finite differences agree with the standalone operators within 3.29e−8 scaled. The first 6/12 momentum rules missed the paired convergence criterion. The 2D spectral FermiMover binding preflight tests the entire active triangular support for timelike hit states. The corresponding BR, EffectiveSF and 1D spectral preflight checks the upper momentum of the positive native measure and their applicable removal envelope. Correlated SF1d uses piecewise cubic extrema. The LocalFGM preflight checks occupied histogram bins across their radial support, including the native zero-momentum atom and MB replacement interval.

The [positive-SRC LocalFGM generated Ahrens check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-elastic-receipt.json) observes 132 native radial activation panels and uses linked LocalFGM histogram weights. The fine total agrees to 9.93e−13 relative. The [SRC=0 C12 meshes](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-atom-elastic-receipt.json) preserve the .442658 probability of the native zero-momentum atom. A [pinned outer-shell suppression point](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/local-suppression-roundoff-witness.json) supports a scoped binary64 upper-tail status check that preserves the raw suppression and its derivatives. The [positive-SRC R0 check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-vertex-receipt.json) qualifies the live vertex radius with two native XML increments. The [EffectiveSF channel-weight check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-effective-elastic-channel-receipt.json) independently splits the native NC angular response threshold and preserves zero response outside support. The [generated massive EM cutoff check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-em-cutoff-receipt.json) perturbs the actual native registry and observes partial angular support. Two native slopes agree with the standalone Jacobian, JVP and VJP within 7.06e−10 relative.

The [split EffectiveSF shape and binding check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-effective-shape-refinement-receipt.json) solves the live forward angular opening and partitions the momentum rule before differentiating. The [ten selected EffectiveSF shape controls](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-effective-shape-selected-receipt.json) now pass the C12 linked stencil checks. The [LocalFGM SRC fraction](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-src-xml-receipt.json) and [cutoff](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-local-cutoff-xml-receipt.json) both have paired standalone and linked derivative evidence inside the observed fill interval. The [generated BR Ahrens Pauli rectangle](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/generated-ahrens-pauli-bin-receipt.json) applies the linked PauliBlocker table to the explicit unsuppressed cross section and retains the discarded response at zero weight. The selected Ma slopes agree with the native finite differences within 1.02e−10 relative.

For a radius-independent generated initial law with an explicit local recoil
Pauli veto, the massive Rosenbluth total intersects its two-body support
with the native Q² limits and uses the independent normalized vertex CDF
in the azimuth mean. The total resolves recoil contacts for the active
bound-nucleon energy law and filters roots that cannot produce a physical
outgoing lepton. The [massive continuation](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/MASSIVE_ELASTIC_TOTAL_CONTINUATION.md)
records linked C12 muon checks at 0.20 GeV. They qualify two BR radius
steps and the two-channel EffectiveSF mixture under their declared
compact profiles. The same-LocalFGM massive branch keeps generation and
recoil blocking at the same radius. The applied uniform-volume,
ground-remnant profile resolves both the live Pauli and the physical
transfer-floor contacts. Its linked whole-rate and two radius-shell
checks use the normalized conditional LocalFGM measure. The matched
density-vertex profile uses the same absolute-radius supports with the
native density factor and its live normalization. Both ground-remnant
scopes have a linked whole-rate comparison and two signed radius
comparisons. The same-radius on-shell scope uses an analytic co-moving
production contact. With a positive Q² floor it excludes the exact
zero-transfer root before dividing the momentum histogram into panels.
The on-shell uniform-volume and matched density profiles both pass the
linked whole-rate and two signed radius checks. The fixed-removal
kinetic scope uses a quadratic hit energy, with separate production
and transfer-floor contacts. Its two vertex profiles pass the linked
whole-rate and signed radius comparisons. A separate fixed-radius
check verifies two live C12 LocalFGM removal steps. The correlated
ForcePositive kinetic profile includes the local Fermi energy and
momentum radical in the hit energy. It passes both linked vertex rates
and signed radius comparisons, and its selected removal column passes
the two linked fixed-radius steps. The Fe56
clipped-density diagnostic also passes the linked whole rate and two
radius steps. The massive same-Local total treats roundoff at internal
open quadrature nodes as part of the integrated response. The point
and genuine support boundary statuses retain their separate checks.

## Form-factor routing and historical LS

Resolved LS and MK provider evaluations keep the parent, elastic and axial XML controls in separate groups. This allows, for example, separate LSNC parent and Sachs magnetic moments, and independent elastic and axial z-expansion coordinates. RunningMA uses lab energy for A>2 and retains the fixed dipole branch for A≤2. Nuclear NewQEL COM and fixed-state invariant integrals take those provider groups through an optional callback preserving the effective transfer. The BBA07/Dipole entry points remain usable by their existing callers.

The alternate-provider receipt covers 12 profiles and 350 nominal points. The [alternate shape](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/alternate-shape-xml-matrix-receipt.json) and [additional consumer](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/alternate-consumer-xml-matrix-receipt.json) matrices check all 225 continuous coordinates exposed by these twelve selected graphs at two independently perturbed native steps and verify standalone Jacobians, JVPs and VJPs. The direct LS cross-section Default child selection fails in both tested G21 and MK19 fixtures because the registry lacks `FormFactorsAlg`. Named ZExp, RunningMA and historical DipoleAndOldIntegrator routes load and report their resolved form-factor children in the corresponding reference checks.

The [Rosenbluth provider matrix](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/rosenbluth-provider-contexts-receipt.json) compares 128 differential and owning-total values over eight provider graphs and eight source contexts. The 256 native derivative comparisons include Galster isoscalar, z-expansion with and without Q4 constraints, heavy and light TE ranges, and the BBA03 transfer switch.

The [free CC consumer receipt](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/free-cc-provider-receipt.json) covers 21 rates across seven scoped native configuration and probe pairs. It compares the historical Q² differential, COM differential and explicitly support-split COM total. The largest nominal relative difference is 8.20e−12. The 42 two-step XML differences agree with compiled Jacobian, JVP and VJP with maximum scaled error 5.88e−9. The fixtures include BBA03, MKFFCC, Galster with transverse enhancement, RunningMA and simultaneous elastic and axial z expansions.

Native Hybrid point calls force Q² when an override selects a pointer different from the default child. In particular, the LS override must use its historical `XSec` contraction. The checked Hybrid adapter rejects a manifest binding that override to the Q² projection of the COM contraction. The route pilot covers 462 rows over all 11 source configurations. Native Hybrid and direct selected-child values agreed at the recorded measure. The pilot had 80 forced-Q² rows and 122 rows with nonzero values. The [native Integral route pilot](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/hybrid-integral-routing-receipt.json) adds 66 actual owner calls across all 11 configurations. It records the empty `Default` native zero. Standalone Hybrid can delegate an owning total to a selected full MECXSec rectangle. The [compiled broad C12 weak total](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/hybrid-standalone-c12-total-receipt.json) agrees with independent native rectangle quadrature within 2.63e−12 relative. The actual VEGAS owning integral differs by 1.07e−5 with a configured relative tolerance of 5e−4. The rectangle now bounds its internal angle reconstruction by the already established geometric limits. This avoids rejecting valid quadrature nodes whose reconstructed cosine rounded one unit beyond those limits. The [nine microscopic weak owners](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/hybrid-microscopic-portable-receipt.json) pass selected C12 scale and refinement checks. The [broader weak owner cases](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/hybrid-broader-weak-owner-receipt.json) add Ar40 antimuon neutrino, Ca40 electron neutrino and O16 tau neutrino. The [actual Fe56 CRPA SuSA proton-cell comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/hybrid-actual-fe56-kf-xml-receipt.json) checks the exact inverse-kF ratio through the owning total and both native finite-difference steps. The [actual EM Config1 owners](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/hybrid-config1-em-owner-receipt.json) add C12 proton and Ar40 neutron with the existing exact zero-tail asset policy. The [portable free routes](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/hybrid-free-portable-route-receipt.json) cover each configured override with the native historical Q² or Rosenbluth measure.

The historical LS QELXSec route has a separate fixed-state contraction and an expectation over the source-selected vertex and momentum rules. The owner uses the PDG ground-state remnant energy for every sampled momentum, even when the nuclear model returns a removal value. The input hit-rest energy, empty-target nuclear type and XML averaging flag select the owner branch. In the G00 C12 pilot, the 1.2 GeV averaged total differs from the mean of three native 2,000-draw seeds by 2.61e−5 relative. The seed spread is 1.30e−14 GeV⁻² with a mean standard error of 4.10e−15 GeV⁻². The 20 GeV held-state result differs by 2.96e−8 relative. The portable historical adapter exposes the held Q² density and checked owning expectation through `legacy_qel_fixed_state_dSigma_dQ2` and `legacy_qel_nuclear_expectation`. The [Fe56 tau check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/legacy-fe56-tau-refined-receipt.json) uses exact tau-production and integrated suppression joins. Its 5.5 GeV refinements agree within 3.64e−9 relative. The fine rate is .0322 standard errors from the three-seed native mean. At 20 GeV it agrees within 6.14e−10 relative with the independently tightened held-state native integral. The ordinary averaged observable conditions on successful momentum generation. The explicit `legacy_qel_sf1d_finite_expectation` and `legacy_qel_sf2d_finite_expectation` observables append the prior model momentum as `prior_px_GeV, prior_py_GeV, prior_pz_GeV` with the matching selected spectral child. It retains that vector after proposal exhaustion inside the 2,000-draw historical estimator. The owner still uses the PDG remnant, independent of the prior stored removal. The held branch makes no draw. Both consumed Default suppression species and any distinct BR generation cell require explicit live bindings. Native finite-history and broader averaged-derivative qualification remain open.

The missing ZExpEL default normalizations remain a source/runtime failure. Alternate elastic z fixtures provide the four missing inputs explicitly. The [Q4 normalization domain](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/ZEXP_CONSTRAINT_DOMAIN.md) identifies the determinant zeros for all positive degrees. The [exact degree-one witness](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/zexp-q4-normalization-domain-receipt.json) confirms nonfinite native elastic and axial output at the pole and finite native–portable agreement on both sides. The native unsplit free COM total cutoff defect and the support-split diagnostic remain separately documented in [the COM validation](FREE_WEAK_COM_PORT.md).

## Pais strange QE

The [linked Pais density and owning totals](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/pais-observables-receipt.json) cover Sigma−, Lambda and Sigma⁰ with Galster isoscalar, RunningMA and transverse enhancement. Their 42 nominal comparisons include the native hit-rest threshold, wrong-hit process zero and the owning total's loss of the assume-free bit on interaction copy. The largest relative differences are 1.75e−15 for densities and 9.92e−14 for totals. Twelve two-step XML estimates agree with the standalone operators to 1.33e−10 scaled.

The [outgoing Pais rectangle check](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/pais-projection-receipt.json) compares one C12 antimuon-neutrino Lambda fixture with direct native Q² quadrature. Root solving in the outgoing laboratory cosine independently determines its Q² span. The 24/48-point native agreement is 5.0e−15 relative, and the compiled `QEL-E0` derivatives agree with both native steps. The stationary bins and selected group layouts are available in `compile_model`.

The explicit `hit_four_vector` representation accepts moving timelike Pais hit states. The native threshold uses the invariant hit mass, the matrix-element contraction uses the PDG hit mass, and RunningMA reads the lab beam energy. The [moving Pais checks](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/moving-pais-observables-receipt.json) cover C12 CC Lambda and Ar40 NC Sigma− with linked owning totals and independent lab rectangles. The outgoing massless-beam, massive-lepton angle equation has a linear contact at cosine ±1. The standalone projection solves that contact explicitly. A [moving Fe56 Sigma0 fixture](../../audit/heading-closure-6-7-8-2026-11-15/heading08-form-factors-qe/moving-pais-sigma0-cc-receipt.json) compares the same observables and two SU3-F steps.

## Reproduction

From the repository, use the pinned native build metadata and `GENIE=/Users/pbarham/opt/genie-dev` for validation commands. The validators use separate processes for consumer-specific XML changes and preserve native receipts before running standalone comparisons.

```sh
.venv/bin/python scripts/build_nuclear_elastic_reference.py
.venv/bin/python scripts/validate_nuclear_elastic.py --out out/heading08-fixed-state --mode em --slice 0
.venv/bin/python scripts/validate_nuclear_elastic_projection.py --out out/heading08-moving-projection --mode em
.venv/bin/python scripts/build_nuclear_elastic_reference.py --oracle qe_hybrid_routes
.venv/bin/python scripts/validate_qe_hybrid_routes.py --out out/heading08-hybrid
.venv/bin/python scripts/build_nuclear_elastic_reference.py --oracle qe_provider_configs
.venv/bin/python scripts/validate_heading08_ff_alternatives.py --out out/heading08-provider --profile zax-order6 --coordinate main:QEL-Z_A6
.venv/bin/python scripts/build_nuclear_elastic_reference.py --oracle free_ccqe_provider_configs
.venv/bin/python scripts/validate_free_ccqe_provider_configs.py --out out/heading08-free-cc --profile double-z --probe 16 --coordinate elastic::QEL-T0
.venv/bin/python scripts/build_nuclear_elastic_reference.py --oracle qe_hybrid_integrals
.venv/bin/python scripts/validate_qe_hybrid_integrals.py --out out/heading08-hybrid-owners
.venv/bin/python scripts/build_nuclear_elastic_reference.py --oracle strange_pais_observables
.venv/bin/python scripts/validate_strange_pais_observables.py --out out/heading08-pais --configuration alternate --hyperon 3122 --coordinate axial::QEL-E0
.venv/bin/python scripts/validate_strange_pais_projection.py --out out/heading08-pais-bins
.venv/bin/python scripts/build_nuclear_elastic_reference.py --oracle strange_pais_observables --version 2
.venv/bin/python scripts/validate_strange_pais_moving.py --out out/heading08-moving-pais --case lambda-cc
.venv/bin/python scripts/build_nuclear_elastic_reference.py --oracle nuclear_elastic --version 2
.venv/bin/python scripts/validate_generated_ahrens_pauli_bin.py --out out/heading08-generated-pauli
.venv/bin/python scripts/build_nuclear_elastic_reference.py --oracle nuclear_ls_legacy
.venv/bin/python scripts/validate_nuclear_ls_legacy.py --out out/heading08-legacy-ls
```
