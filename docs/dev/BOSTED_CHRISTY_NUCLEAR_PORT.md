# Named Bosted–Christy nuclear profile

This layer ports the pinned `BostedChristyEMPXSec/Fit` nuclear
branches. It is an inclusive alternative, not an additional RES channel. The
owning reference is GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`,
`Physics/Resonance/XSection/BostedChristyEMPXSec.cxx`, by Igor Kakorin / GENIE,
implementing the Christy–Bosted fits. GENIE and the scanner remain read-only.
The accepted free density and its observables are described separately in
[BOSTED_CHRISTY_PORT.md](BOSTED_CHRISTY_PORT.md).

The owning helpers are sealed in
[`nuclear-helper-seal-v1/seal.json`](../../audit/full-port-execution-2026-10-31/bosted-christy/nuclear-helper-seal-v1/seal.json):
336 scalar pilot values and all 191 represented XML coordinates at two native
finite-difference steps pass. The maximum scaled XML discrepancy is 1.785e-6
against the predeclared 2e-5 gate. Five focused tests and four isolated
native-free value/JIT/JVP/VJP cases pass. Six coordinates have local zero
partials in this fixture; all remain represented.

The full nuclear density is separately sealed in
[`nuclear-density-seal-v1/seal.json`](../../audit/full-port-execution-2026-10-31/bosted-christy/nuclear-density-seal-v1/seal.json).
It passed 96 native values across D/C12/Ar40, both hit species, e-/e+, and
UseMEC off/on. All 208 represented XML coordinates pass two native steps at
E=10 GeV, four W/Q² points per target, e-minus/proton-hit and UseMEC=true;
maximum scaled discrepancy is 2.503e-6 against the 2e-5 gate. Three focused
tests and three isolated groups (12 values, all 208 JVP/VJP coordinates) pass.
The outgoing projection is separately sealed below. These receipts do not
qualify tune routing or other observables.

The inputs preserve the native distinctions:

- `PM` is the laboratory mass, `MP` the response-fit mass, `AM` the deuterium
  and MEC2009 mass, and `MD` the deuterium smearing mass. None is replaced by a
  physical target mass or aliased to another XML coordinate.
- A=2 uses the native 20-node rule for W²>1.30 and 200-node rule otherwise.
  Its F1 is per nucleon and is multiplied by two once; R comes from the
  independently smeared proton response. `UseMEC` controls its six-parameter
  correction only.
- A>2 uses the native 99-node discrete smearing, with pF=kF/2, the configured
  separation energy and literal weights divided by 100. Its proton/neutron
  combination, 13-cell Afit corrections, MEC2009 addition and final EMC
  factor follow the owning source in order. MEC2009 is present independently
  of `UseMEC` in this branch. No external species multiplier or second
  momentum integration is added.
- The A-indexed maps preserve lexical first insertion for same-A XML aliases,
  selection of the first map key not below A, and final-key fallback. kF and
  separation energy are clipped at zero; p18 remains signed. The selected
  native entries are exported and checked per comparison.
  Current comparisons contain positive ion keys only. Negative ion keys are
  explicitly rejected before selection: Python's floor division would not
  reproduce the native signed-integer parser. The
  [guard-only bridge](../../audit/full-port-execution-2026-10-31/bosted-christy/negative-ion-schema-guard-v1/result.json)
  proves unchanged accepted positive-key selection and numerical source;
  it does not add a negative-ion profile.
- The seven fixed smearing arrays are explicit input assets, extracted with
  their source hash. They retain their native normalization. Their internal
  cells are separate from phase-one XML controls.

The helper campaign represents 191 XML coordinates: 141 elementary response
coordinates, PM/AM/MD, six MEC cells, eight MEC2009 cells, nine EMCalpha cells,
three EMCc cells and 21 map entries. Its selected map routes span A=2–100.
Afit and the four XSec cuts are not helper inputs that affect these outputs.
The full nuclear density represents 208 coordinates, adding the
13 Afit cells and four cuts. A coefficient that is inactive for one target or
point is recorded as a local zero partial, not globally removed.

The density measure is d²σ/dW dQ² in GeV⁻⁵ per nucleus. Only the four native
configured W/Q² cuts are imposed. The public wrapper additionally declares
its regular positive-W, positive-Q², nonzero-Eprime arithmetic domain; native
singularities are not cancelled to introduce finite extensions. Malformed
inputs, configured cut zeros, negative or undefined native-compatible values
remain distinct. All raw gradient statuses are unqualified: a selected XML
receipt, not a finite value, certifies a partial derivative.

Discrete branch ties (W²=1.30, shifted-node thresholds, map clipping), the
Q²=0.3 MEC clamp, EMC x endpoints and the MEC2009 1e-9 cutoff need their own
coordinate-specific dispositions. No general energy, mass, table-cell,
arbitrary-target or moving-cut integral derivative claim follows from local
XML comparisons. The pinned native `Integral` dereferences an uninitialized
integrator; this layer refuses that call and does not reinterpret a supported
box integral as a native total.

The outgoing projection uses the actual stationary hit, incident and final
lepton masses in the W/Q² ↔ Eprime/cosine transformation. These physical masses
remain independent of all four fit masses. Its measure is GeV⁻³ per nucleus
per unit cosine; divide by 2π for per steradian. Its
[separate seal](../../audit/full-port-execution-2026-10-31/bosted-christy/nuclear-projection-seal-v1/seal.json)
accepts 96 native values (maximum relative discrepancy 1.90e-12), plus all
208 XML columns at two steps at the same E=10 GeV selected density points.
The bridge verifies 833 prior native receipts and transports their stencils
through the independently checked native Jacobian; no new native XML calls
are needed because the coordinate map has no represented XML dependence.
Maximum scaled FD discrepancy is 2.503e-6, and the separate pure-AD chain
check is 9.76e-12. Two focused geometry/status tests and three isolated groups
(12 values, all 208 JVP/VJP coordinates) pass. There is no outgoing finite-bin,
general energy or physical-mass derivative, or moving-target claim.

The separate regular-box integral is qualified in
[`nuclear-integral-seal-v1/seal.json`](../../audit/full-port-execution-2026-10-31/bosted-christy/nuclear-integral-seal-v1/seal.json).
At E=10 GeV, its explicit user rectangle W=[2.18,2.42], Q²=[0.08,0.24]
is clipped by live configured cuts W=[2.2,2.4], Q²=[0.1,0.2]. The three
cases use D/C12/Ar40, electron/proton-hit and UseMEC=true. The conservative
domain checks prove that every shifted response node stays above its relevant
thresholds, deuterium stays on its 20-node branch, EMC is inside both clamps,
and A>2 MEC2009 stays below its literal cutoff throughout the box.

The integral uses dW dQ² and returns GeV⁻² per nucleus, preserving child
validity statuses. All 208 represented XML coordinates pass two native steps,
including the four live cut controls; maximum scaled discrepancy is 1.118e-9
against the unchanged 2e-5 gate. The 8→12 rule refinement changes values by
at most 2.27e-14 and all-coordinate gradients by 1.139e-11. Matching native
Gaussian values agree within 5.52e-16; independent native adaptive results
at two tolerances agree within 2.52e-10 and 3.44e-12. Three focused tests and
three isolated all-208-coordinate value/JIT/JVP/VJP groups pass.

The first whole-function reverse compilation was stopped before producing a
derivative checkpoint; its artifacts are preserved. Scalar-JVP continuation
reused verified native values and retained the same production formulas,
inputs and gates. Locally zero columns remain represented. These receipts do
not qualify boxes crossing discrete surfaces, unrestricted kinematic or
physical-mass derivatives, outgoing finite bins, other targets/configurations,
or the undefined native Integral.

The stationary charged-lepton selector extension and its separate value, XML
transport and isolated proofs are documented in
[BOSTED_CHRISTY_CHARGED_PORT.md](BOSTED_CHRISTY_CHARGED_PORT.md). The electron
regular-box certificate above retains its original scope.
