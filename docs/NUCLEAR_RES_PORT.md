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
[the source audit](../audit/full-port-execution-2026-10-31/weak-res/nuclear-source-v1/regularity.md).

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
[the independent provenance review](../audit/full-port-execution-2026-10-31/review-res-nuclear/resolution-result.json)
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
inactivity. The [factor seal](../audit/full-port-execution-2026-10-31/weak-res/nuclear-factor-seal-v1/seal.json)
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

The [density seal](../audit/full-port-execution-2026-10-31/weak-res/nuclear-density-seal-v1/seal.json)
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
The [independent source review](../audit/full-port-execution-2026-10-31/review-res-nuclear-xsec/result.json)
found no additional support, mass or measure mismatch in this composition.

Stationary RS/BRS supported-density integrals are under separate numerical
qualification in `res_nuclear_integrals.py`. Their source geometry retains
the charged-pion Pauli jump in W and both live Pauli Q² interfaces. No
integral acceptance follows from the point-density seal. Nuclear-state
convolutions and cached native total/spline behavior remain separate work.
