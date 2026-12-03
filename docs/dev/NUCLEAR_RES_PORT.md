# Stationary nuclear weak RES layers

`models/res_nuclear.py` implements the dimensionless species multiplier and
analytic Pauli factor at a stationary, on-shell hit-nucleon state. It is not
a nuclear momentum, removal-energy or vertex average. The selected target,
hit species, model family and measure are static inputs; the selected Fermi
table coefficients remain live numerical inputs.

The owning equations are pinned GENIE `b230cbdd`
`ReinSehgalRESPXSec.cxx:298–365`,
`BSKLNBaseRESPXSec2014.cxx:675–736`, and
`MKSPPPXSec2020.cxx:1254–1300`. The GENIE Collaboration owns the upstream
physics implementation. This library independently expresses its numerical
equations in pure JAX/x64.

RS and BSKLN use the source's shadowed three-momentum-transfer squared in
the Pauli formula; MK uses physical Q². RS/BSKLN retain the initialized factor
one when the pion square root is negative and every native comparison is
false. The overlap branch overwrites the central branch in the native order.
Selected singular divisions remain invalid. Positive-momentum joins are C²,
as established by the independent polynomial interface factorization in
[the source audit](../../audit/full-port-execution-2026-10-31/weak-res/nuclear-source-v1/regularity.md).

The multiplicity is Z for a proton and A−Z for a neutron. The assume-free
switch bypasses both multiplicity and Pauli. MK applies Pauli only to
`d³sigma/(dW dQ² dcos(theta_pi))`; its explicit-azimuth four-dimensional
density receives species count alone. Therefore integrating that native
four-dimensional density over pion azimuth does not reproduce its blocked
three-dimensional density.

Table selection exactly follows native isotope lookup and nearest-Z fallback,
with the sorted nuclear-PDG tie rule. Tables must be explicitly supplied.
The validation adapter permits the actual named `Default` and `SuSA` tables
and rejects unknown names before native's silent Default fallback. Requested
selectors and perturbed cells are checked against exported actual metadata;
[the independent provenance review](../../audit/full-port-execution-2026-10-31/review-res-nuclear/resolution-result.json)
closed that adapter issue. The parametrized branch applies for A≥6 and
retains source species scaling; its internal parametrization constants are
phase-two inputs, not additional XML coefficients.

The bounded factor campaign contains 5,760 stationary states for each named
table: RS, BRS and MK, both table/parametrization switches, the 14 listed
nuclei plus C13 nearest-isotope fallback, both hit species, CC/NC, all six
signed flavors across the target matrix, and MK three/four-dimensional
measures. Energies are 20 GeV; exact W/Q² points are in the fixtures. Native
nuclear/free pairs independently determine the multiplier. This factor
qualification does not by itself qualify a complete pure nuclear density.

All 24 SuSA and 28 Default table cells are exposed and compared at two
finite-difference steps separately for each of the three families. Local
zero columns are recorded explicitly; these samples do not imply universal
inactivity. The [factor seal](../../audit/full-port-execution-2026-10-31/weak-res/nuclear-factor-seal-v1/seal.json)
verifies 636 immutable native configurations. Maximum relative value error
is 1.78e-15 and the maximum value-normalized finite-difference error is
4.47e-8, below the fixed 2e-5 gate. Eleven focused tests and four native-free eager/JIT/JVP/VJP cases
cover the factor implementation and its execution contract.

`models/res_nuclear_xsec.py` separately composes the pure elementary RS,
BSKLN and MK densities with these factors. It retains their support,
normalization-cell, angular-endpoint and parameter validity contracts.
This density layer now has its own bounded point and elementary-XML qualification,
as recorded below.
Its natural density unit is GeV⁻⁵ per nucleus. No nuclear integral, folding,
alternative BSKLN/FF selector or complete tune closure is implied by the
factor receipt. Errors and qualification belong to the calling checked
operator; low-level factor `valid`/`regular` flags are not acceptance claims.

## Complete stationary density qualification

The [density seal](../../audit/full-port-execution-2026-10-31/weak-res/nuclear-density-seal-v1/seal.json)
records pure elementary-plus-nuclear predictions against direct native
`WithPauliBlock` values. The separate E = 20 GeV matrix contains 576 points
for C12, Ar40 and C13 with all six signed neutrino flavors, both hit species
and currents, plus both MK measures. Its maximum relative discrepancy is
1.34e-11. These are the exact recorded W/Q² and pion-angle fixtures; no
unrestricted energy, angular-endpoint or target certificate is implied.

At E = 5 GeV, 96 additional points test C12/Ar40 and the selected RS/BRS
resonances or MK channels. Native central differences at two steps pass for
all represented elementary XML controls: 12 RS, 17 BRS and 29 MK coordinates.
The maximum value-normalized error is 3.38e-7 against the fixed 1e-4 gate.
The named BRS default form factors and MKCC/MKEM with Galster/Dipole are
explicit; other providers or BSKLN variants are not promoted by this slice.
Pointwise zero columns do not qualify moving-cut integral derivatives.

Seven focused tests and four isolated native-free eager/JIT/JVP/VJP cases
check complete-density execution. The first test run omitted x64 setup and
is retained as a failed harness receipt; the corrected x64 run passes.
The [independent source review](../../audit/full-port-execution-2026-10-31/review-res-nuclear-xsec/result.json)
found no additional support, mass or measure mismatch in this composition.

## Bounded stationary RS/BRS integrals

`models/res_nuclear_integrals.py` now has a separate
[integral seal](../../audit/full-port-execution-2026-10-31/weak-res/nuclear-integral-seal-v1/seal.json).
It integrates the supported W/Q² density in GeV⁻² per nucleus, retaining the
charged-pion Pauli jump in W and both live Pauli Q² interfaces. The source
inversion, physical versus mean masses and native measure were
[independently reviewed](../../audit/full-port-execution-2026-10-31/review-res-nuclear-integrals/result.json).

Four C12-neutron delta-resonance integrals at E = 1.5 GeV cover RS and BRS,
CC and NC. All named elementary controls plus the selected SuSA neutron cell
are compared to native central differences at two steps: 13 RS and 18 BRS
coordinates, 62 checks. Maximum value-normalized derivative error is
7.99e-07 against the fixed 2e-5 gate. Independent 24→48 rules change
values by at most 6.37e-09 and gradients by 8.74e-08 in the same normalization.
Native normalization counts remain in their stated local cells; zero columns
at this resonance do not establish global inactivity or every cap-dominance
regime.

The value-only domain matrix contains 28 cases: at E = 5 GeV, C12 electron,
Ar40 muon and C13 tau beams, both signs and currents, for both families;
four additional E = 2 GeV tau CC cases are physical zeros. The maximum
native relative discrepancy is 8.09e-09, and 32→64 value refinement is
2.62e-10. Six focused tests and four isolated native-free
value/JIT/JVP/VJP execution cases pass.

The native reference calls actual `Integral` with bare caching disabled and
an empty spline list, and separately records the source-equivalent adaptive
observer's value, error, status and evaluation count. Every accepted native
record is finite, status zero and nonexhausted. This does not qualify the
default cached/spline execution or turn its reported error into a rigorous
bound.

The initial coarse Wcut stencil failed the derivative gate at native adaptive
tolerances 1e-11 and 1e-12. Both original stencils pass at 1e-13; two finer
stencils also pass at 1e-11. The
[numerical diagnostic](../../audit/full-port-execution-2026-10-31/weak-res/nuclear-integral-wcut-diagnostic-v1/summary.json)
and failed stencils are retained. No gate was relaxed and no universal
derivative of adaptive execution is claimed.

An initial JIT-only BRS failure came from artificial ULP-width panels between
aliases of the same forward Q² endpoint. Exact alias barriers and complete
safe inactive kinematics fix it without smoothing or extending the native
endpoint density. The [repair bridge](../../audit/full-port-execution-2026-10-31/weak-res/nuclear-integral-empty-panel-repair-v1/source-bridge.json)
preserves the failure and verifies earlier valid RS rules.

The low-level integral remains a raw numerical rule: its finite `valid` flag
is not a derivative certificate and its numerical error is NaN. Exact
physical boundary ties, other resonance/provider/table profiles and
nuclear-state convolutions remain separate work. Archived
native caches have byte-verified manifests; the factor seal's
`restore-cache.py CAMPAIGN_DIR` restores them for replay without recomputation.

## Bounded stationary MK integrals

`models/res_nuclear_mk_integrals.py` now separately integrates the blocked
three-dimensional `dW dQ² dcos(theta_pi)` density. The
[MK integral seal](../../audit/full-port-execution-2026-10-31/weak-res/nuclear-mk-seal-v1/seal.json)
binds the pure implementation, native density oracle, XML derivatives,
refinement, domain cases and standalone execution. Values are GeV⁻² per nucleus.
The native mean nucleon/pion masses, live Pauli Q² joins, species factor and
coherent pion-angle density are retained. This is a stationary on-shell
profile, without a nuclear momentum, removal-energy or radius convolution.

Two C12 cases at E = 1.5 GeV are derivative-qualified: CC neutron channel 2
uses the fresh-total integrand with Wcut = 1.7 GeV, while NC proton channel 4
uses the supported density with MK-WMax = 1.55 GeV. The latter uses its
analytic Q² lower bound of zero. Literal native NC fresh totals remain
unsupported because the source's square root of a roundoff-negative Q²
minimum can be undefined. The two profiles are deliberately distinct.

All 32 represented XML coordinates pass two native finite-difference steps:
29 elementary coordinates, integrator Wcut and the two selected C12 SuSA
cells. The maximum value-normalized derivative error is 1.044e-6 against the
unchanged 2e-5 gate. Local zero columns do not establish universal inactivity.
Pure rules 24/32/32 → 40/48/48 refine values by at most 4.95e-9. The small
FermiConstant coordinate additionally uses a 56/64/64 scalar rule after
verifying actual reverse AD equals the exact quadratic identity 2σ/GF;
all-column value-normalized derivative refinement is at most 1.36e-7.
The original coarse-refinement failure and tiny-GF native finite-difference
cancellation are retained. Larger GF central steps are exact for its quadratic
dependence; other stencils and all acceptance gates remain unchanged.

A separate 16-case value matrix covers all 14 SPP channels at E = 5 GeV,
all six signed probes over C12, Ar40 and C13, plus two E = 2 GeV tau CC
zeros. Maximum native relative error is 9.43e-11 and value refinement is
6.47e-9. Its exact fixtures are in the seal. This does not
extend the derivative scope to energy, masses, arbitrary targets or physical
boundary ties. Two focused tests and two isolated native-free
value/JIT/JVP/VJP cases pass. The independent
[source review](../../audit/full-port-execution-2026-10-31/review-res-nuclear-mk-integrals/result.json)
found no new measure, Pauli-interface or support defect.

The oracle performs independent deterministic quadrature of unchanged native
XSec, with native XML inputs active at every node. It does not call or certify
an adaptive GSL Integral, cached total or spline. Numerical error remains NaN
in the raw rule. The native four-dimensional azimuthal density is unblocked,
so integrating it over pion azimuth is not identified with this blocked
three-dimensional integral. Other form-factor/table choices and nuclear-state
convolutions remain separate work.
