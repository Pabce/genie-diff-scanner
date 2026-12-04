# Nieves RPA dependencies

`nuclear_nieves_rpa` provides the literal real/Delta Lindhard functions and
CN/CT/CL polarization coefficients from pinned GENIE
`NievesQELCCPXSec`. The standalone functions expose their scalar inputs and
return explicit finite-validity and branch-tie information. They do not
provide a nuclear average, cross-section total or numerical error bound.

The relativistic helper combines the two real terms at ±q0 and preserves twice
the symmetric imaginary contribution. The complex function is in GeV². The
Delta helper retains the native literal fm⁻¹ masses and coupling, thresholded
width and three pzeta expressions at |z|<.01, the ordinary complex log, and
|z|>50.

High-order angular refinement exposed cancellation in the native real-log
formula. The log odd in q0 cancels before evaluation. For q² = q0² − |q|² and
EF² = m² + kF², define A(s,t) = q² + 2s EF q0 + 2t kF |q| with s,t = ±1.
The product of the two factors in the remaining log ratio equals
(m/q²)⁴ times the product of the four A(s,t). This identity permits using the
larger of those two factors and the four A(s,t) to recover the log ratio.
At a Fermi endpoint its cancelling logarithmic coefficient is evaluated
from the product A(s,+) A(s,−). The exact value limit is zero for a vanishing
coefficient times its singular log. The Delta log term likewise tends to
zero at z=±1. Both endpoint values are continuous and the point derivative
status records the tie.

A [linked Ar40 angular-node probe](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-rpa-log-limits-v1/summary.json)
retains the literal native values at four affected nodes and on both sides.
At one node the linked native density at the refined potential was
3.20418e-10 GeV⁻² while nearby native densities were approximately
2.79792e-10 GeV⁻². The portable formula remained finite through all four
interfaces. These are point-value limits at isolated interfaces of the
integral, with no positive-width clipping of the kernel.

Polarization takes A*rho(r), A*rho(0), mean nucleon mass and the ordered species
Fermi inputs explicitly. Its imaginary helper applies the native additional
antineutrino swap. The real and Delta functions are used only when imU<0;
otherwise the coefficients are unity. Positive imU is retained. The owning
cross section's imU>1e-6 veto and its RPA=false/assume-free reset belong to the
caller and are not silently moved into this helper.

The value pilot has 126 independent linked-native rows: 18 relativistic,
36 Delta and 72 polarization cases, including C12, Ar40 and Pb208, three
radii and both signs. The largest component-scaled discrepancy is 2.075e-10
under the unchanged 3e-10 gate; it occurs in a cancellation-sensitive real
Lindhard value at small kF. This pilot covers ordinary-log and large-|z|
Delta branches. A separate nine-case q0=0 probe covers the negative-real log
cut, the small-|z| branch and both sides of .01/50. Its deliberately extreme
kF inputs are branch tests, not physical nuclear targets. Native negative
imaginary signs agree in eager and JIT modes.

The derivative pilot independently checks twelve input coordinates at two
native steps: q0/momentum/kF/mass for the relativistic function;
q0/momentum/density/kF for Delta; and radius/q0/momentum/mass for local-density
polarization in Ar40/Pb208 with both signs. The maximum scaled finite-difference
discrepancy is 9.279e-8, below the unchanged 3e-6 gate. The density service and
species momenta remain live in the radius derivative. These are bounded input
profiles, not derivatives through exact width/log/branch interfaces.
The exposed hbarc, pion mass and internal Delta constants have no independent
native derivative qualification in this slice. They are not XML fit controls.

Three focused regressions and an isolated thirty-output/twelve-input
eager/JIT/JVP/VJP proof pass; the latter takes 4.40 seconds with native reads and
images absent. The first standalone test harness omitted x64 and failed its
value test with float32 output. That harness and failure remain archived;
production source, native outputs and gates were unchanged when enabling x64.

Source and branch reviews live under `review-nuclear-nieves-rpa`. The full
source/runtime/asset/checkpoint lock is
`nuclear-nieves/rpa-seal-v1/seal.json`. RPA-on fixed-state composition is a
separate module and evidence package. Coulomb, QvalueShifter, nuclear-state
folds and native Integral remain independent obligations.

### Stock G18 antineutrino dispatch

The wheel includes `genie_diff_scanner.assets/nieves_g18_signed_manifest.json` for
`compile_model` with `nieves_owning_total`, a 1 GeV muon antineutrino,
C12, CCQE, and a struck proton. Enable JAX float64. The fixed LocalFGM source
uses 0.025 GeV removal, a normalized shell measure and tabulated stock
potentials. The two rules contain 544 and 816 radii. The wheel also contains
the pinned Fermi table. Both manifest and rule identities are checked.

Use `free_parameters` to select columns. The total is proportional to
`QEL-CC-XSecScale * cos(CabibboAngle)^2`. At positive scale the two
derivatives are the rate divided by scale and minus twice the rate times the
tangent of the angle in radians. Selecting the scale at zero yields an
undefined derivative. The cutoff of the unoccupied SRC tail, the two MB removal
parameters and the nuclear-influence energy threshold have zero columns inside
the stock branch. The CoulombScale column is available at nominal scale.
Evaluation compares both rules and derivatives require successful value and
gradient statuses. Focused installation tests exercise moving and stationary
rows. Independent whole-rate and Coulomb-stencil qualification remains open.
