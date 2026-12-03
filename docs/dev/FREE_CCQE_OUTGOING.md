# Free CCQE outgoing observables

The stationary free-nucleon COM profile now supplies an outgoing energy spectrum
and finite energy/angle integrals through `compile_model`, using the existing
[42-coordinate manifest](../../config/free-ccqe-com.json). All six signed neutrino
flavors retain their charged-lepton mass and unequal initial/final nucleon masses.

| Observable | Input columns | Measure per nucleon |
| --- | --- | --- |
| `dSigma_dEprime` | energy_GeV, Eprime_GeV | GeV⁻³ |
| `lepton_energy_bin` | energy_GeV, Eprime_lower_GeV, Eprime_upper_GeV | GeV⁻² integral |
| `lepton_energy_angle_bin` | previous three, costheta_lower, costheta_upper | GeV⁻² integral |

These observables include the full azimuth. Bins return integrals, not averages.
The outgoing energy and angle lie on a one-dimensional two-body curve; an ordinary
`d2Sigma_dEprime_dcostheta` density is deliberately unavailable. Nuclear folding
and experimental flux/acceptance averaging remain separate operations.

For initial mass Mᵢ and final mass M𝒇, Q² = 2Mᵢ(E−E′)+Mᵢ²−M𝒇², hence
`dSigma_dEprime = 2 Mᵢ dSigma_dQ2`. The angular preimage is solved analytically,
with unsquared sign conditions rejecting extraneous quadratic roots. Massive
tau profiles can have two distinct energy intervals inside one angular bin;
both contribute. Physical full-sphere endpoints do not introduce redundant
internal roots. No smoothing or tolerance-based removal of physical intervals
is used. The low-level geometry retains live energy and angular endpoints.

The [compiled CCQE contract](COMPILED_FREE_CCQE.md) governs parameters, constants,
status precedence and selected/full Jacobian, JVP and VJP. Bins compare 64 and 128
log-Q² nodes per active panel by default. Invalid/reversed/nonfinite bounds stay
invalid even in otherwise empty support; valid empty or zero-width bins are
physical zero. Exact angular-fold ties conservatively reject derivatives.
Numerical refinement diagnoses availability; it does not establish a general
native qualification or an error bound.

The [recorded qualification](../../audit/continuous-campaign-2026-11-09/observable-tranche/free-ccqe/acceptance.json)
checks saved native energy-spectrum values across all six signed flavors and 40
full-support totals. Eighteen new finite-bin comparisons use native COM amplitudes
at 2,816 nodes, with a separate polynomial-root construction of their intervals.
All 42 XML derivatives pass two native FD steps in four E=5 GeV muon/tau-neutrino
bins, together with full JVP/VJP checks. Independent Decimal 70 readback of 336
FD comparisons has maximum scaled discrepancy 6.96e−11 against 3e−5. Native Q²/E′
outputs separately verify the coordinate transform. The original reference
runtime is checked before and after the native run; cached request, output and
registry identities are verified. There are 169 fresh native vectors in this
bounded extension, and none in the two family-adapter lanes.

The geometry tests also cover neutrino/antineutrino bin partitions, both tau
branches, an independently refined COM-angle integration, live endpoint
sensitivities, and invalid/empty/coarse-rule rejection. Two initial test failures
are retained: insufficient independent COM-angle reference resolution, then a
redundant physical-endpoint root producing a roundoff sliver. Increasing only
the independent reference order and removing the redundant roots resolved them
without changing acceptance gates. The final 65-test regression and three guarded
standalone observable/operator profiles pass. Wider native finite-bin domains,
other form-factor selectors and nuclear/tune closure remain open.
