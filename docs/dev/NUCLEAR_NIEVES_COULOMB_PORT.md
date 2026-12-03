# Nieves fixed-state Coulomb and Q-value composition

`nuclear_nieves_coulomb` implements an explicit fixed-state local-density
profile of the pinned Nieves CC model. `differential_at_potential` accepts the
potential in GeV; `differential` composes the independently qualified pure
Coulomb potential with a caller-selected quadrature. Both retain the native
COM measure per nucleus per unit cos(theta*) and phi*, in GeV^-2. Neither
performs a nuclear-state average or implements native Integral.

The local outgoing-lepton energy is E_local=E_lepton−sign*Vc. The two native
kinetic-energy vetoes are retained, followed by the factor
p_local E_local/(p_lepton E_lepton). Only the lepton three-vector used to form
the effective transfer is changed to the local momentum magnitude. The tensor
still uses the physical outgoing-lepton four-vector, rotated with the new
transfer direction. The relative Q-value shift multiplies q0_tilde before its
support veto and form-factor evaluation. Its exact-target/default selector is
static; the selected value remains live.

OnShell binding disables RPA, Lindhard support and Pauli blocking, but **does
not disable Coulomb**. The physical initial mass, mean tensor mass, species
count, native factor 1/4 and energy-delta normalization are unchanged. RPA is
an explicit static selector. The first profile requires Nieves' actual
empty-target nuclear model to resolve to LocalFGM and uses the recorded
BBA07/Dipole form-factor providers.

Invalid active potentials/shifts remain invalid even in forbidden kinematics.
Finite negative native responses remain signed and UNQUALIFIED. Raw gradients
are UNQUALIFIED and numerical errors are NaN. At the potential radius clamp,
the composed wrapper propagates UNDEFINED_DERIVATIVE. Exact support or
competing-boundary ties have no ordinary derivative qualification.

The native default `vcr` integral has its own loose numerical settings. The
adapter exports that actual potential and public native XSec, and separately
reconstructs the density through linked native FF/tensor/delta services at
that same potential. It checks this public bridge for every state. It then
uses two independently refined split integrals of the linked native vcr
integrand as a distinct potential profile. No fitted normalization or changed
native source/ABI is used. The private header access is development-only and
preserves the native object layout.

The initial value package under
`audit/full-port-execution-2026-10-31/nuclear-nieves/` records:

- `coulomb-pilot-v1`: six profiles and 864 fixed states. C12, Ar40 and Pb208,
  six flavors/signs, E=.8/8 GeV, one nonzero initial momentum, two COM cosines,
  UseNuclearModel/OnShell, RPA off/on, both RmaxMode prescriptions, and signed
  or zero CoulombScale are represented. The optional shifter uses distinct
  C12/default values in the first four profiles.
- Public/default-potential and independently converged-potential comparisons
  both pass. Maximum density discrepancy is 9.77e-12. The default native-vcr
  density differs from the refined-potential density by up to **0.4503%** in
  this sample; those profiles must not be treated as numerically identical.
- `coulomb-build-tests-v2`: four focused tests pass. The initial observer
  compilation's unsupported TVector3 division and its multiply-by-reciprocal
  repair are preserved in `coulomb-build-repair-v1`; no scientific native
  result existed before that repair.
- Independent source reviews are `review-nuclear-nieves-coulomb` (cf2efd37)
  and `review-nieves-coulomb-observer` (bbb4db4d).
- `coulomb-values-seal-v1/seal.json` locks this bounded value-only package.

The all-46-XML/radius derivative campaign, center/clamp/threshold domain
extension and isolated execution proof are separate work and are not promoted
by the initial value seal. Six C12 bound states at the configured target shift
are native physical zeros; the initial derivative-selection guard incorrectly
required strictly positive rates before any numerical work. Its correction
is preserved separately and keeps the zeros under the unchanged derivative
gates. Nuclear averages, arbitrary model/table dispatch, full tune closure,
and native adaptive totals remain unfinished.
