# Literal Rein–Sehgal electromagnetic dependency

`models/res_rs_em.py` implements the pinned GENIE
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`
`ReinSehgalRESPXSec/EM-NoPauliBlock` free-nucleon density. The owning source,
`BaryonResUtils::BWNorm`, Breit–Wigner helpers and electromagnetic amplitude
polynomials are by the GENIE Collaboration. This separate module preserves
the existing C12 resonance implementation.

The measure is d²σ/dW dQ² in GeV⁻⁵ per hit nucleon. Native massive charged-lepton
support and the native massless U/V response are retained separately. The
vector factor uses the nucleon-mass exponent ½−IR, and the electromagnetic
axial amplitude is exactly zero. The native cap uses the Rein–Sehgal
else-chain, which differs from MAID's exclusive resonance-index cap.

The native-value pilot passes 684 rows spanning all 18 resonance labels,
free protons and neutrons, and all six charged-lepton signs/flavors. The
maximum scaled difference is 7.44e-15. Three focused tests pass, and two
isolated proton/neutron value/JIT/JVP/VJP proofs exercise the complete
13-coordinate model vector without GENIE, ROOT, native subprocesses or
reference-repository reads. All 13 resolved model controls pass two native finite-difference steps on
110 fixed interior WQ² samples, with maximum scaled error 4e-08.
The [final source/runtime/payload seal](../../audit/full-port-execution-2026-10-31/maid/fallback-rs-em-seal-v1/seal.json)
verifies the native request archives, active XML precedence, loaded images,
all derivative readbacks and both isolated proofs.

The resolved scalar manifest contains the three CC/NC/EM scales, RES-Zeta,
RES-Omega, RES-Ma, RES-Mv, WeinbergAngle, CKM-Vud, Wcut and the three native
resonance-width controls. The CC/NC scales, Zeta, Ma, Weinberg angle and Vud
are inactive in this electromagnetic branch. Wcut is locally inactive for
the interior derivative fixture but remains a live physical support boundary.
The phase-service Q² cut is a separate explicit constant fixed at its resolved
value for these receipts; it is not included in the 13 model-read controls.

The width controls remain live in the fresh Simpson normalization and the
cap. Numerical qualification requires an unchanged odd Simpson count and
unchanged cells at both pion pseudothreshold and physical-threshold
interfaces. It does not certify crossing those numerical topology boundaries,
the physical cap or Wcut. No native first-use cache history is reproduced.

The initial regular input domain requires finite positive vector mass,
Omega, width controls, masses and widths, a nonnegative electromagnetic
scale, and resolved positive constants. Malformed input and nonfinite
derived responses remain distinct from physical zero. Raw gradient status
is unqualified except for explicitly flagged undefined boundary ties;
selected-coordinate evidence supplies any qualification externally.

This is a standalone elementary dependency. The owning MAID fallback
composition, nuclear motion or blocking, full totals, outgoing-lepton bins,
global cuts, energy derivatives and unrestricted parameter domains require
their own evidence. Pilot and operator receipts are under
`audit/full-port-execution-2026-10-31/maid/fallback-rs-em-*`.
