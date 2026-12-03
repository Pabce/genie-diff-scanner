# Direct Nieves/Simo/Vacas MEC profiles

`models.mec_nieves` and `tensor_valencia` implement the pinned GENIE
NievesSimoVacasMECPXSec2016 point calculation for six neutrino/antineutrino
flavors, explicit CC/NC currents, general nuclear targets and inclusive, pn,
Delta and Delta-pn tensor selections. These are direct numerical profiles,
not resolved tunes. The selected pn and Delta subsets overlap the inclusive
result and must not be added as independent contributions. Native NC reuses
CC tensors and charge-exchange Q values; numerical compatibility does not
establish a distinct physically validated NC model.

The implementation independently expresses the GENIE Collaboration's
NievesSimoVacasMECPXSec2016, MECUtils, MECXSec and original
TabulatedLabFrameHadronTensor contraction at commit `b230cbdd`. It uses the
strict external tensor reader and native clamped bilinear interpolation.
No upstream tensor payload is distributed. All 28 original Nieves assets are
hash-locked in native receipts; the SuSAv2 loader defect described in
[GENERAL_MEC_PORT.md](GENERAL_MEC_PORT.md) is a separate asset profile.

Native exact-target FullAll lookup takes precedence over the mass-number
fallback. The fallback maps He4 and A=9–14 to C12; A=15–21 to O16; A=22–32 to
Si28; A=33–49 to Ca40; A=50–89 to the table's Z=28,A=56 label; A=90–159 to
Z=56,A=112; and heavier nuclei to Z=104,A=208. Other A<9 routes are explicitly
unsupported. Actual target proton/neutron counts set the native square-root
pair combinatorics. Missing all/pn/guard assets raise or produce MISSING_ASSET;
there is no nearest-file fallback. Native all and pn dependencies are required
even when an exact-target inclusive formula could omit the latter algebraically.

The guard uses unshifted stored q0/q3; interpolation uses q0 minus the native
charge-exchange Q value. Shifted coordinates outside the table clamp to its
boundary, rather than becoming zero. The Q value is an explicit PDG-mass input
for the actual target and probe sign. An absent daughter mass is not invented.
The original Valencia contraction has its native factor-two structure functions,
its native antineutrino sign and no additional CKM factor or global Q² cut.
The incident-mass distinction between stored guard q3 and contraction q3 remains
in the low-level pure kernel.

Both MEC-CC-XSecScale and MEC-NC-XSecScale are exposed in their consuming
profiles. Optional QvalueShifter multiplies Q by 1+Shift, using exact-target
QvalueShift@Pdg or QvalueShiftDefault. Optional MECScaleVsW retains all active
scalar/vector reads, native insertion precedence, cubic interpolation, endpoint
defaults and the misspelled MECScleVsW endpoint XML keys. Table paths, provider
selectors, map membership, vector counts and tensor subsets are discrete inputs;
the selected continuous values and moving knots stay inside AD. No tensor
construction parameter is represented as a frozen continuous fit coordinate.
Tensor contents are explicit low-level inputs, with their microscopic production
physics outside the XML-first phase.

Point results have a leading component axis. The point domain is open Tl>0;
exact zero-kinetic endpoints are not promoted by this slice. Natural units are GeV^-3 per
nucleus for d²sigma/(dTl dcos(theta)). Finite projection/total units are GeV^-2
per nucleus. Raw rule errors are NaN: an OK numerical status is not a convergence
certificate. Table/guard/map boundaries carry derivative-domain restrictions.

Finite native responses can be negative in the original tables/contraction.
Twelve fresh Ar CC E=2 points confirm values down to -4.0203909873908644e-23.
The default profile reports UNQUALIFIED with NaN at these points, distinct from
malformed input. Explicit `Profile(..., signed_response=True)` preserves signed
native numerical values and signed integrals. This compatibility policy does
not make negative responses valid probability densities; it never clamps them
to zero. The failed strict total pilot and the signed response proof are kept.

`mec_nieves_integrals.integral_q0_q3` integrates a finite stored-q0/q3 rectangle
intersected with angular bounds. It splits at live shifted tensor knots and
physical-angle intersections. `native_total` uses the native MECXSec T/cos
rectangle and live NSV-Q3Max: this parameter is not a sharp q3 veto. Above
E=NSV-Q3Max, the native lower T and cosine bounds move with that parameter.
At E=NSV-Q3Max or the explicit native threshold, derivatives are unqualified.
Inclusive/no-hit threshold is the final lepton mass; hit-pair profiles require
an explicit native KPhaseSpace threshold. Optional MECScaleVsW integrals still
raise NotImplementedError until the extra moving spline/map roots are qualified.

The native integration selector, gsl-max-eval and gsl-relative-tolerance are
numerical controls. Native split-integral is read but unused. The deterministic
pure kernel targets the same domain without claiming to reproduce VEGAS random
sampling or to inherit its error estimate. One-ulp angular reconstruction in
coincident root panels is constrained to the known integration interval; the
original failing pilot is preserved.

The [final point replay](../../audit/full-port-execution-2026-10-31/mec-general/nieves-v3/summary.json)
checks 432 baseline points: nine targets, six flavors, CC/NC and four tensor
subsets. Maximum relative difference is 1.67e-13. Two baseline scale coordinates
and the 45-coordinate optional profile (including those scales) pass two-step
fresh native finite differences. The initial optional campaign is retained as
an oracle-parser failure: a target key containing '=' was split incorrectly.
The fixed adapter parses the final assignment delimiter and verifies every
numeric/vector/selector override against the concrete resolved registry.

The [finite projections](../../audit/full-port-execution-2026-10-31/mec-general/nieves-integrals-v2/summary.json)
check Ar CC inclusive and Ar NC antineutrino Delta-pn, including scale and
Q-value-shift derivatives at two native FD steps. A separately
[qualified native-domain integral](../../audit/full-port-execution-2026-10-31/mec-general/nieves-total-qualified-v2/qualification.json)
checks C12 CC E=2 with NSV-Q3Max=0.3, rules 4/6, independent native point
quadrature and all three selected XML coordinates (scale, Q shift, Q3Max).
This is one qualified integral profile, not blanket total-rate qualification.

The native MECXSec [signed total diagnostic](../../audit/full-port-execution-2026-10-31/mec-general/nieves-total-signed-v3/summary.json)
records its actual numerical settings separately. Default C12 E=1 VEGAS differs
from the refined deterministic result by 2.63e-5. Its finite MC difference is
not an estimated deterministic quadrature error or a derivative certificate.
The [isolated standalone check](../../audit/full-port-execution-2026-10-31/mec-general/nieves-standalone/receipt.json)
loads only explicitly named external tensor assets and rejects native modules,
reference code reads, native library loading and subprocess callbacks.

Full P13 remains open: optional W-map finite integrals, wider total/threshold
profiles, empirical MEC, and tune composition are not promoted by these receipts.
Existing C12 modules and controls are unchanged.
