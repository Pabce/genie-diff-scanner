# MAID resonance port in development

The source is the pinned GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`
MAID helicity providers and `MAIDRESPXSec`, by the GENIE Collaboration.
This port preserves the checked-out off-resonance longitudinal convention.
It does not choose a different physical continuation or modify native XML.

The MAID2007/2008 helicity pilot has passed 936 native points across six
named proton/neutron configurations, 13 resonance labels, two W values and
six Q² values. Its maximum scaled difference is 2.56e-15. Three focused tests
pass. The all-coefficient native derivative campaign is still running, so
these value receipts do not yet qualify every XML partial or any cross section.
The native-value comparison includes missing and real-photon-only provider
states, preserving their availability flag separately from their zero vector.

The provider receives explicit resolved scalar parameters and three by five
amplitude coefficients. P11 has separate A12/S12 fits; generic amplitudes have
independent static Has flags. The native polynomial contains the Q⁸ term
`c4*(Q²)^4`. The neutron MAID2008 selector continues to use the MAID2007 fit
namespace, as natively configured. The proton/neutron constructor and each
selected source or generic override must be exported and checked independently.
F35/F37 shape coordinates are initially checked at Q²=0 only; introducing
virtual dependence changes native provider availability and requires a distinct
qualification. Separate RSOriginal and P33 QStar/RSLab providers are now
sealed separately in [MAID_RS_PORT.md](MAID_RS_PORT.md): 1,296 points, all five scalar coordinates at two native steps in six profiles, and six isolated JIT/JVP/VJP proofs. This dependency certificate does not promote a cross section.
The full RS provider covers all 18 native resonance labels and preserves its
own vector-factor convention, parity and separate BaryonResUtils pole masses.

The density module has passed a bounded value pilot: 3,360 native rows in
seven named configurations, with maximum relative density difference
5.97e-15 and partial-width/line-shape differences below 7.27e-15. Its XML
derivative campaign has completed the ordinary Default profile in
[MAID_DEFAULT_DENSITY_PORT.md](MAID_DEFAULT_DENSITY_PORT.md); other profiles
remain in progress. It exposes a
stationary free p/n density in dW dQ², GeV⁻⁵ per hit nucleon, for the six
charged-lepton signs/flavors. Native EM KPhaseSpace uses the actual final mass;
the owning Hand-flux formula still uses its literal massless angular relation.
Those conventions are kept distinct. The initial density observer uses an
explicit A=1 ion and assume-free bit and exports their actual values.

The owning density profile uses `G21_11m_00_000`, whose active CommonParam
contains the MAID resonance list and whose ModelConfiguration selects MAID.
An earlier direct-model request under `G21_11a_00_000` failed construction
on missing `MAID2007Resonances` before producing native rows. That failed
attempt is preserved; no XML or registry completion was applied. The
helicity-only dependency receipts retain their own G21_11a namespace.

The first density profiles use `MAIDW2`, no RS fallback, and no native RS W cap.
DirectAS and the P33-only RSFBridge equations, MAID/RS running-width choices,
full π/2π/η partial widths and convention corrections are transcribed. Numerical
qualification is profile-specific; a selector's presence in the module is not
evidence that it has been checked. The default named configurations and the
explicit MAID2008 comparison configuration are separate native requests.

The six actual per-resonance width parameters are explicit inputs. Density
`DeltaMass` may supply the P33 fallback pole mass, while the selected helicity
provider has its own independent `DeltaMass` XML namespace. They must not be
silently identified. The owning clipped Källén meson momentum retains its
lower pseudothreshold branch. Negative or zero branching factors follow the
native partial-width vetoes. The developing checked density declares positive
finite masses, pole width, phase cut and electromagnetic coupling; general
singular parameter domains are not promoted.

Missing native providers return the no-fallback physical zero. Malformed
inputs remain invalid, and nonfinite numeric responses remain unqualified
even if NaN comparisons would otherwise mask them as zero. Every raw gradient
status is unqualified until a selected-coordinate receipt supplies evidence.

The developing density manifest represents 428 resolved continuous controls:
four model scalars, six parameters for each of 13 resonances, and 173 controls
in each separate proton/neutron helicity provider. Native optional reads are
included. For ordinary virtual-density derivatives, zero shape parameters
that activate a real-photon-only provider are explicit unqualified topology
boundaries. Zero partial-width branch coefficients in an enabled channel are
also conservatively unqualified. They remain in the manifest and are never
silently assigned qualified zero gradients. Local interior Wcut partials do
not certify a moving-boundary integral.

All 380 regular Default-density forward derivative columns are saved. Separate
native-free proton and neutron value/JIT/JVP/VJP proofs passed, each using the
entire 380-coordinate vector. All 760 native two-step derivative comparisons now pass for this profile,
with maximum scaled discrepancy 1.6361e-5. The other 48 controls remain
explicit provider-availability boundary exclusions.

The separate RS-provider density composition has passed 1,920 owning native
rows across DirectAS-RSOriginal, DirectAS-RSOriginalP33, RSOriginalP33 and
RSOriginalP33-QStar, with maximum relative difference 7.37e-15. Four focused
tests pass. Its 92-coordinate manifest keeps the four model controls, 78
per-resonance controls and two five-scalar providers separate. The first
DirectAS-RSOriginal density profile now has its own complete all-92-coordinate
certificate in [MAID_RS_DENSITY_PORT.md](MAID_RS_DENSITY_PORT.md); the other
three derivative campaigns remain open. An independent AST comparison verifies that response,
support and flux arithmetic is unchanged from the ordinary MAIDW2 density.
Its actual nested native RS providers and momentum conventions are asserted.

A separate outgoing-lepton projection is in development. Its physical massive
stationary map has determinant 2 M p_in p_out/W and multiplies the native WQ²
density into dEprime dcos, GeV⁻³ per nucleon; divide by 2π for per sr. The
projection preserves child failure statuses and excludes zero lepton momentum.
The independent owning native projection pilot passed 3,668 points in seven
ordinary profiles, with maximum relative difference 8.17e-13 and Jacobian
difference 1.41e-14. The ordinary Default projection now has all380 regular XML columns and
760 transported native comparisons sealed in
[MAID_DEFAULT_PROJECTION_PORT.md](MAID_DEFAULT_PROJECTION_PORT.md); the other
six ordinary profiles retain value-only projection evidence. Physical-mass
and outgoing-coordinate derivatives and finite bins remain separate.

The current pole manifest follows each actual resolved construction schema:
absent `Mass@P33`, `Width@P33` and `Xr@P33` use the separate model Delta
fallback controls. Introducing those optional overrides changes which fallback
is active and requires a separate explicit schema/profile. Likewise, the
selected MAID fit namespace is not blanket qualification of every possible
generic shadow alias.

The first fresh P33 total is separately qualified for the checked regular
MAIDW2/PionOnly stationary profile in
[MAID_REGULAR_TOTAL_PORT.md](MAID_REGULAR_TOTAL_PORT.md). It retains the live
pion threshold and Wcut, native massive Q² support, and Hand-flux upper
support. The two E=4 GeV electron/positron target cases have all 36 selected
XML derivatives, rule refinement, independent native adaptive comparisons
and isolated JVP/VJP proofs. Muon/tau and RS-provider total campaigns remain
separate. Native Gaussian, independent owning-geometry adaptive, and literal
default Integral diagnostics remain distinct numerical profiles.

The three advertised RSOriginal-BW compositions are implemented in a separate
module under validation. They keep native BaryonResUtils masses/widths distinct
from MAID resonance masses, live Simpson normalization within its count cell,
Delta radiative line shapes, and MAID's exclusive resonance-index W cap. They
do not import Rein-Sehgal's different cap else-chain. Native BWNorm cache
history is excluded from the fresh-configuration profile.

The full fresh inclusive total, cached `MAIDRESXSecFast` behavior, outgoing-lepton
projection/bin closure, nuclear motion, fallback composition, remaining selector
profiles and tune integration remain open. Existing C12 and other resonance
modules are unchanged.
