# Bosted–Christy electromagnetic response profile

The isolated `models/bosted_christy.py` response helpers transcribe the pinned
GENIE BostedChristyEMPXSec implementation into pure JAX. They are dependencies
of an inclusive electromagnetic fit, an alternative to exclusive RES/SPP
composition. They must not be added to overlapping resonance descriptions.

The first bounded slice is the named `Fit` profile's proton transverse and
longitudinal, and deuterium transverse responses. `sigma_resonance` and
`sigma_nonresonance` return GeV^-2; the fitted microbarn normalization is an
explicit constant supplied from the resolved native observer. The deuterium
selector forces transverse response, as native. Every one of the 141 scalar
or vector XML coordinates consumed by these helpers is an explicit numerical
input. The native angular momenta, damping and other internal fit constants
are separate inputs. Raw helper calls are unchecked; point thresholds and
singular parameter configurations require an explicit declared domain.

The [response seal](../../audit/full-port-execution-2026-10-31/bosted-christy/response-seal-v1/seal.json)
records 120 values at scaled error 2.25e-15 and all 141 coordinates at two
native central-difference steps. Maximum scaled derivative error is 1.90e-6
against the unchanged 2e-5 gate. Three focused identity tests and three isolated
native-free value/JIT/JVP/VJP cases over all 141 inputs pass. This response-helper seal alone does not qualify differential XSec, nuclear smearing,
finite-integral, tune-routing or full-family qualification. The separate nuclear layer represents mass roles AM/MD, the deuterium MEC
term, nuclear removal/kF/p18 maps and nuclear fit/EMC vectors; see
[BOSTED_CHRISTY_NUCLEAR_PORT.md](BOSTED_CHRISTY_NUCLEAR_PORT.md). The free
layer below additionally represents PM and four optional W/Q² bounds.

The pinned source contains limitations that must remain visible:

- `Integral` dereferences `fXSecIntegrator`, which neither constructor nor
  `LoadConfig` initializes. The observer never calls this undefined path.
  A future deterministic supported-density integral is a separate observable.
- The A<2 branch with W²<=1.155 leaves W1 and R uninitialized. Those free-target
  points are excluded explicitly, with no fabricated physical zero.
- The free p/n choice uses actual target Z, not the selected hit PDG. The
  observer uses ion-encoded A=1 targets and exports actual A/Z.
- `ValidKinematics` checks configured W/Q² bounds only. It does not impose
  generic RES energy or charged-lepton support. The response contraction uses
  massless electron kinematics; future projections must preserve the distinct
  configured fit masses and actual interaction mass.
- UseMEC controls only the deuterium extra contribution. The A>2 MEC2009 term
  is unconditional in the owning XSec implementation.

Source attribution remains with Igor Kakorin, the GENIE Collaboration and the
Christy–Bosted fits. The native observer calls the linked owning helper code
and exports its actual resolved arrays; it does not reimplement the reference
responses. Source/configuration inventory is under
`audit/full-port-execution-2026-10-31/bosted-christy/source-plan-v1`.


The exact helper grid uses W = 1.1, 1.232, 1.5, 1.7 and 2.5 GeV, and
Q² = 0.01, 0.3, 2 and 8 GeV², with six response components at each point.
Value errors are normalized by the largest response magnitude at that point;
derivative errors use that normalization and the coordinate scale. Five
columns are locally zero at the nominal fit: Resbp[6], ResbD[6], ResAL0[1],
Resd[1] and Rese[1]. They remain explicit inputs and were checked natively;
these local zeros are not global inactivity claims.

The original coarse MP stencil failed. A separate native step study found
errors 2.75e-4, 1.72e-5, 1.08e-6 and 6.72e-8 under successive fourfold step
reductions, consistent with central-difference curvature. The accepted
campaign uses fixed fractions 1.25e-5 and 3.125e-6 for all coordinates, with
the original gate and unchanged production source. Its saved complete
Jacobian and native cache were reused only after source/identity checks.
The failed attempt and all four diagnostic stencils remain archived.

The advertised native `Default` separately fails construction on missing
`NBostedChristyFitEM-ResAT0ps`. This is distinct from the named `Fit` response
profile and from the uninitialized integrator pointer. No native Integral
was called. The [independent source review](../../audit/full-port-execution-2026-10-31/review-bosted-response/source-review.json)
checks the literal resonance widths, amplitudes, branching residuals,
deuterium special damping and nonresonance formulas without broadening the
bounded numeric scope.

The separate `models/bosted_christy_xsec.py` free-target density is now accepted
within the [free-density seal](../../audit/full-port-execution-2026-10-31/bosted-christy/free-seal-v1/seal.json).
It keeps PM distinct from MP, selects neutron response from target Z, preserves
the proton longitudinal/transverse ratio for that neutron response, and applies
only the native configured cuts. Its measure is d²σ/dW dQ² in GeV^-5 per A=1
target; this is not an outgoing-lepton density or a per-steradian measure.

Forty E=10 GeV native rows span proton/neutron targets, both hit species and
electron/positron probes at (W,Q²) = (1.1,.3), (1.232,.3), (1.5,.01), (1.7,2)
and (2.5,8), in GeV and GeV². Maximum relative value error is 8.19e-16.
All 146 represented XML coordinates pass two native central-difference steps
at fractions 1.25e-5 and 3.125e-6, with the unchanged 2e-5 scaled-error gate.
The four cut columns here have only local interior point derivatives; moving
cut contributions to an integral require separate evidence. Four focused tests
and four isolated native-free value/JIT/JVP/VJP cases pass. The first unrolled
standalone proof reached its compilation time cap; that attempt is preserved.
The successful proof uses two vectorized target groups with the same inputs,
source and derivative comparisons.

The raw density retains UNQUALIFIED gradient status. Its external receipts
cover only those local parameter neighborhoods. The native low-W uninitialized
branch and zero denominators remain rejected without algebraic continuations;
malformed inputs, physical zeros and unsupported arithmetic are distinct.
This free-density seal does not claim nuclear smearing, native Integral,
Default construction, tune dispatch or full-family closure. The separately
qualified supported-box integral below has its own live-cut evidence.

The stationary outgoing-lepton projection is separately accepted in the
[projection seal](../../audit/full-port-execution-2026-10-31/bosted-christy/projection-seal-v1/seal.json).
`bosted_christy_projection.outgoing_density` returns GeV^-3 per target per unit
cosine; divide by 2π for per sr. Its exact incident/final electron masses and
physical hit-nucleon mass are explicit geometry inputs. They do not replace,
or move with, the fit XML masses PM/MP. The Jacobian is 2 M p_in p_out/W.

The same forty W/Q² images pass native Tl/cosine comparison at 4.78e-12.
All 146 projected XML partials agree with the transformed prior native
finite-difference stencils (maximum scaled error1.36e-6); 585 prior native
receipts were verified and reused with no fresh finite-difference calls,
because the physical coordinate map has no represented XML dependence.
The separately computed projected AD agrees with transformed point AD at
2.85e-11. Three independent massive-map/measure tests and four isolated
native-free value/JIT/JVP/VJP cases pass. A source-only independent review
checks the mass signs, determinant and native KineUtils branch. This does
not qualify outgoing finite bins, moving nuclear targets or native totals.

The [supported-box seal](../../audit/full-port-execution-2026-10-31/bosted-christy/integral-seal-v1/seal.json)
accepts a separate deterministic observable in `bosted_christy_integrals`:
E=10 GeV free proton/neutron, user W[1.1,2] GeV and Q²[.05,2] GeV²,
intersected with explicit configured W[1.2,1.8] and Q²[.1,1.5]. Its result
is GeV^-2 per A=1 target. All four XML cuts move real boundaries in this
profile. All146 coordinates pass two native FD steps (maximum scaled
error1.20e-7). The24/32→40/48 rule refinement is6.53e-16 in value and
6.81e-14 in scaled derivatives. Native Gaussian comparison is1.64e-15;
a separately adaptive direct-W/Q² integration agrees within2.74e-11 with
status0 and no exhausted panel cap. These are numerical comparisons, not
rigorous model or quadrature uncertainty bounds.

The integral requires an explicit box above both the uninitialized free-W
region and the pion threshold, positive Q², and positive internal outgoing
energy throughout active support. Live meson thresholds and resonance knots
partition the squared-W/log-Q² rule. It preserves any invalid/unqualified
child disposition even when signed values sum positive. That status-only
repair followed the unchanged146-column campaign; its archived arithmetic
bridge, five focused tests, successful fine-rule child statuses and two
native-free value/JIT/JVP/VJP proofs preserve the original numerical evidence.
An initial constant-folded status observer differed by two ULP from the
saved dynamic-parameter value; its overstrict bitwise assertion is retained.
The dynamic-input comparison uses the existing2e-13 standalone roundoff gate.

This supported box is never labelled the native `Integral`, which remains
undefined by its uninitialized integrator member. It does not establish all
possible boxes or outgoing finite bins. The separately qualified nuclear
20/200/99-node helpers, density, projection and regular box are documented in
[BOSTED_CHRISTY_NUCLEAR_PORT.md](BOSTED_CHRISTY_NUCLEAR_PORT.md).

The additional fixed-state muon/tau point and outgoing profiles, including
the conditional XML derivative transport, are documented in
[BOSTED_CHRISTY_CHARGED_PORT.md](BOSTED_CHRISTY_CHARGED_PORT.md).
