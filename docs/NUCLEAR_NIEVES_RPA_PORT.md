# Nieves RPA dependencies

`nuclear_nieves_rpa` provides the literal real/Delta Lindhard functions and
CN/CT/CL polarization coefficients from pinned GENIE
`NievesQELCCPXSec`. The standalone functions expose their scalar inputs and
return explicit finite-validity and branch-tie information. They do not
provide a nuclear average, cross-section total or numerical error bound.

The relativistic helper preserves the two real-log terms at ±q0 and twice the
symmetric imaginary contribution. Units convert through the explicit hbarc;
the complex function is in GeV². The Delta helper retains the native literal
fm⁻¹ masses/coupling, thresholded width and three pzeta expressions at
|z|<.01, ordinary complex log, and |z|>50. No singularity regulator, density
fit or replacement logarithm branch is introduced. Singular nonfinite native
expressions remain outside the qualified finite profile.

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
