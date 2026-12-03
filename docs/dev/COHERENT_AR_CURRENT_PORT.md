# Alvarez–Ruso direct current and five-fold density

This bounded slice ports `AlvarezRusoCOHPiPDXSec::DXSec`, including the four
complex diagrams, pion distortion, literal wavefunction finite differences,
two-panel spatial quadrature and leptonic contraction. It consumes the
[sealed nuclear/eikonal dependencies](COHERENT_AR_PORT.md). The Interaction
wrapper, its additional phase-space checks, outgoing-lepton projections and
total integration remain separate unfinished work.

Beam and final-lepton energies are GeV; polar/relative azimuthal angles are
radians. The direct output is **10^-38 cm²/(GeV sr²)**, per final-lepton energy
and both final solid angles. It is not the wrapper's GeV^-3 value and not an
angular-bin average. Low-level masses and nuclear geometry use the explicit
native fm conventions. The scalar named result has no component-sum semantics.

The implementation retains all sixteen native diagram expressions, their
complex interference and neutrino sign, the direct/crossed Delta and nucleon
propagators, the current-specific medium correction, the 0.0001 wavefunction
stencil and ROOT 6.40 Bessel approximation. These are pure JAX operations with
live supplied constants; no native callbacks or runtime table reads occur.

At the pinned source, the apparent physics `GetDoubleDef` lines in
`AlvarezRusoCOHPiPXSec::LoadConfig` are commented out. `ARConstants` initializes
its physics constants directly and reads particle masses from the PDG service.
`UseLookupTable` is present in XML but not consumed by this implementation.
There is no active continuous physics XML coordinate in this direct slice.
Supplied internal constants are retained as inputs, but their derivatives have
not been qualified. Integrator numerical controls belong to the later total.

The [current seal](../../audit/full-port-execution-2026-10-31/coherent-ar/current-seal-v1/seal.json)
checks four C12 neutrino points: CC and NC at `(E, El, theta_l, theta_pi, phi)`
equal to `(1, .65, .12, .18, .7)` and `(2, 1.6, .08, .12, 1.2)`.
The CC lepton is a muon and the NC lepton is massless. Maximum relative density
error is 5.09e-11; the four-current agrees within 7.46e-11 under its recorded
component scaling. Twelve Bessel points agree within 6.11e-16 absolute.

At each E=1 point, all five coordinate derivatives pass two native central
stencils, with maximum value-scaled error 4.95e-6 against the unchanged 3e-5
gate. The original energy stencil 2e-4 failed at 3.38e-4. The
[preserved diagnostic](../../audit/full-port-execution-2026-10-31/coherent-ar/current-fd-scale-diagnostic-v1/summary.json)
demonstrates convergence down to 2e-5 and 1e-5. The resumed campaign reuses both
saved AD records and the two matching native energy vectors; only the eight
remaining coordinate vectors are new. Four focused tests and two isolated
value/JVP/VJP checks pass. These are bounded checks, not a performance claim.

The native direct object reuses its wavefunctions when the pion energy changes
by at most 1e-10 fm^-1. The pure kernel represents the current-state wavefunction.
The [request-order audit](../../audit/full-port-execution-2026-10-31/coherent-ar/current-sequence-audit-v1/result.json)
verifies every represented nonzero change exceeds 6.58e-5 fm^-1; exact-energy
angular changes can reuse the same wavefunction. Arbitrarily close-energy
sequences and derivatives of the literal history-dependent cache are excluded.

Raw derivative statuses remain `UNQUALIFIED`, even where these fixtures pass.
Malformed input, intrinsic physical zero and unsupported singular boundaries
are distinct. This slice does not qualify arbitrary energy/angles, other
targets/flavors/signs, internal constants, the wrapper, totals, or a tune.
