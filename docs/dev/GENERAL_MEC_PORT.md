# General-target SuSAv2 MEC: direct profiles

This work extends the inclusive SuSAv2 MEC density beyond the preserved C12
implementation. It implements native target scaling, all nine removal-energy
branches, electrons and all six CC neutrino/antineutrino flavors. The existing
C12 modules and their 36-control interface are unchanged. P13 remains open:
Nieves, empirical MEC, general-target SuSAv2 QE and complete tune dispatch are
separate work. This is a direct configured profile, not a full-tune prediction.

## Native equations and assets

The reference is GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.
Equations and conventions come from the GENIE Collaboration's
`SuSAv2MECPXSec.cxx`, `TabulatedLabFrameHadronTensor.cxx`, `MECUtils.cxx`,
`MECScaleVsW.cxx`, `QvalueShifter.cxx`, and `FermiMomentumTable.cxx`.
The development oracle invokes unchanged native `XSec(kPSTlctl)` in a fresh
process per registry configuration. It sets `Tl`, cosine, `Q0` and `Q3`; the
last two are necessary for the optional scaling algorithm. No event sampler is
used, and no native source/configuration/asset is edited.

The explicit tensor input is always the C12 inclusive `MEC_EM` or `MEC_FullAll`
response, as selected by the native model. Native non-C12 scaling is
`A/12 * (kF_target/kF_C12)^2`, using the proton entries from the resolved
Fermi-momentum XML table. Exact-PDG lookup precedes closest-Z lookup; aliased
entries share one live parameter. The tensor guard neglects incident-lepton
mass while the contraction retains it. The EM transverse factor of one half,
weak antisymmetric sign, CKM factor and positive-part clamp are preserved.

`load_tensor` requires a strict, identified external asset. No tensor payloads
are distributed in this repository. A missing tensor passed to the model gives
`MISSING_ASSET`; malformed files raise an explicit loader error. Microscopic
parameters internal to the supplied opaque tensors are unavailable, not valid
zero-gradient coordinates. This is the phase-one XML scope.

### Native weak-asset reader failure

The pinned C12 `MEC_FullAll` asset has SHA-256
`c3532aa17a0488c581cff9c09bad2e23ac3b54be1f9b22edf9e1c12a493eb77f`.
Its third payload token is `1.32624736935e-312`, a representable double
subnormal. The local C++ library sets the stream failure flag when extracting
it; GENIE's unchecked reader subsequently stops extracting entries and uses
uninitialized/stale locals. The observed zero cross sections are failed-asset
evidence, not physics. The public loader rejects this identified asset profile.
The [parser reproduction](../../audit/full-port-execution-2026-10-31/mec-general/parser-diagnostic)
and [original pilot](../../audit/full-port-execution-2026-10-31/mec-general/pilot-001)
are retained.

Weak qualification uses an explicitly separate diagnostic copy: replace only
that token by `0.0`, preserving all other 804004 payload entries byte for byte.
This is a numerical edit, not a claim of exact floating-point rounding. Its
absolute magnitude is below `1.327e-312`. More strongly, the affected Wxx
interpolation cell has `q3 <= 0.005`, hence physical `Q2 <= 2.5e-5`, below the
fixed weak cut `1e-4`. Every supported weak energy shift and multiplicative
control retains this guard, so the edited entry cannot contribute to a supported
weak prediction. This support argument does not repair the original reader.
The copy's source/output hashes and exact transformation are recorded by the
validator. Original native libraries and assets remain untouched.

## Active XML controls

`parameter_keys(profile, parameters)` gives the exact active coordinate set.
Unknown or inactive keys are rejected. Required model scales, carbon/reference
and selected target removal energies, selected table kF values, the weak
`CKM-Vud`, and the EM `EM-Q2-min` stay live. Carbon/reference removal coordinates
can cancel algebraically in the weak C12 case; that is a tested zero derivative,
not omission. `MEC-NC-XSecScale` is read but inactive because native ValidProcess
rejects NC. Ca40/Ni58/Au197 removal entries are read but never selected by the
native mass-number branches.

Optional `QvalueShifterAlg` uses the exact-target override when present and its
live default otherwise, applied to the native reference charge-exchange Q value
plus the target removal shift. Its explicit reference Q value is a PDG-mass
input. No silent mass-table lookup occurs in production.

Optional `MECScaleAlg = MECScaleVsW` keeps the lower-boundary spline ordinates
**and abscissae**, W knots, weights and default weight live. The misspelled
native keys `MECScleVsW-LowerLimit-Weight` and
`MECScleVsW-UpperLimit-Weight` are intentional. Absent endpoint weights inherit
the live default. Native first-insert behavior at duplicate map knots and
end-interval cubic extrapolation are preserved; topology coincidences carry
an undefined-derivative status. Algorithm selectors and filenames are discrete
choices requiring a separately resolved profile, not numeric derivatives.

## Measures, status and validation

`differential` returns a component-first `Prediction`: scalar `.total` is
`d²sigma/(dTl dcos(theta))` in natural `GeV^-3` per nucleus. Use `vmap` for point
batches. Invalid input, missing assets and physical zero are distinct. Raw
numerical error is `NaN`, meaning unassessed. A valid status does not assert
quadrature convergence or a domain-wide physics qualification.

`integral_q0_q3` integrates a finite guard-coordinate rectangle in `GeV^-2`
per nucleus. It includes the native Jacobian `q3/(E * p_final)`, splits tensor
knots, support and cut boundaries, and differentiates their live positions.
It is separate from native `MECXSec::Integral` and its numerical settings.
The optional W-weight integral is explicitly unavailable until its additional
moving spline/map boundaries are independently qualified. Point support for
that control is not an integral promotion.

The first bounded baseline contains 126 native points: nine target/removal
branches, seven probes, two interiors. Maximum relative density discrepancy is
`4.52e-14`. All 22 required and 51 optional XML coordinates pass fresh native central
finite differences at two steps; four additional tail/default coordinates are
checked where their derivatives are nonzero. Eight optional spline/default
profiles add 24 native points. Two interior finite-bin projections match native
quadrature and pass two-step FD for all six active coordinates each. Their
maximum scaled FD discrepancy is `1.61e-7`. The 23 focused tests include an
independent moving-cut boundary-flux check; seven probes pass native-free
eager/JIT/AD checks using explicit tensor inputs. Raw quadrature errors remain
unassessed outside these bounded receipts. Detailed results are recorded under [susa-v1](../../audit/full-port-execution-2026-10-31/mec-general/susa-v1).
Campaign checkpoints bind inputs, native executable/source/config/library and
external asset hashes. Native outputs are reused only after verifying these
identities; failed attempts remain inspectable. Final acceptance counts and
source hashes are in that [qualification receipt](../../audit/full-port-execution-2026-10-31/mec-general/qualification.json).

Continuous registry doubles are converted to float64 even when native JSON
spells their value as an integer. Discrete selectors and vector sizes are not
AD coordinates. A retained early projection-harness failure demonstrates why
this distinction matters. A coarse W-knot FD failure is also retained: reducing
its step by twenty decreased the error by approximately four hundred, and
further halving gives the expected factor-four improvement under the unchanged
acceptance gate.

Reproduce after creating the runtime exporter linker receipt with
`scripts/build_reference.py` in the configured native environment:

```bash
source /Users/pbarham/opt/genie-dev/setup_m5.sh
unset GXMLPATH
.venv/bin/python scripts/build_mec_general_reference.py
.venv/bin/python scripts/validate_mec_general.py \
  --out audit/full-port-execution-2026-10-31/mec-general/susa-v1 \
  --derivatives --projections --shapes --tails
```

The collector rejects ambient configuration overlays. Its own Fermi-table
perturbations use a fresh, explicit, hashed overlay containing only that XML;
named-tune CommonParam precedence is verified independently. Heavy work holds
`out/full-port-heavy.lock`, emits progress and checkpoints each native config.
