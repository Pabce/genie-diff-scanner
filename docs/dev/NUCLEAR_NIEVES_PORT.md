# Fixed-state Nieves CC dependencies

The bounded `nuclear_nieves` profile implements the native fixed-state
`kPSQELEvGen` density with RPA=false, Coulomb=false, no QvalueShifter, and the
resolved LwlynSmithFFCC/Dipole → BBA07/Dipole form-factor providers. These are
explicit direct-model fixtures. They do not establish closure of a tune whose
ordinary Nieves configuration enables RPA and Coulomb corrections.

The state uses the existing source-locked QELUtils binding and COM geometry.
The density is per nucleus per unit cos(theta*) and phi*, in GeV^-2. The
on-shell initial energy enters the normalization and tensor spinor; the mean
initial/final nucleon mass enters the Nieves tensor, while the physical initial
mass remains in the form factors. The native extra factor 1/4 is retained.
The energy-delta Jacobian cancels the outgoing lepton and recoil denominator
energies, leaving p*/sqrt(s). Species count occurs exactly once.

The physical lepton and incident vectors are rotated by the native shortest
rotation taking the effective transfer to +z, including its antipodal +y axis
choice. Only the six tensor entries actually retained by the pinned source are
contracted. No off-diagonal terms are invented and no LS replacement is used.
The supplied LS form factors are converted by factors 1/2, 1/2, -1 and -1/M.

Nieves retains an imaginary-Lindhard support veto even when RPA is false. The
implementation therefore distinguishes the actual initial/final Fermi momenta
resolved by Nieves' *empty-target* nuclear-model selector from binding and
PauliBlocker inputs. Its initial/final species ordering precedes the additional
antineutrino swap inside relLindhardIm. The native veto is imU>1e-6, not imU>0.
Q2tilde<=1e-6, the bound-state nonpositive effective energy transfer, phase-space
limits and optional Pauli blocking remain explicit. OnShell binding uses the
native assume-free bit and disables the nuclear support/Pauli branches while
retaining the nucleus's species count.

Malformed active inputs remain invalid even in a physical-zero region. Raw
successful gradients remain UNQUALIFIED and numerical errors are unavailable.
Negative finite tensor responses are retained; they do not become accepted
positive densities. This fixed-state service does not average a nuclear model,
condition an event proposal, or implement native Integral.

Current value evidence is in
`audit/full-port-execution-2026-10-31/nuclear-nieves/`:

- `tensor-pilot-v2`: 36 native tensor and 24 imaginary-Lindhard observations;
  maximum scaled difference 6.94e-16. Tensor rows supply the native form factors
  and use assume-free polarization, so this is a dependency comparison.
- `state-pilot-v1`: 192 actual native QELUtils/Nieves fixed-state densities,
  six C12 flavors/signs at E=.8/8 GeV, two momenta, two COM cosines,
  UseNuclearModel/OnShell, and Pauli off/on. All values pass, including 32 native
  zeros; maximum relative discrepancy 6.66e-14.
- `state-tests-v1`: three focused rotation, invalid-input and open-forbidden
  gradient tests pass.
- `state-xml-v1`: all 42 form-factor/model XML coordinates pass two native
  finite-difference steps on 24 selected nonzero states. The maximum scaled
  derivative error is 4.84e-8 under the unchanged 3e-6 gate. Actual providers,
  selectors and ordered local Fermi momenta are asserted for every configuration.
- `state-standalone-v1`: all 24 points and 42-coordinate JVP/VJP directions
  pass in an isolated eager/JIT process, with native images and reads absent.
  `state-seal-v1/seal.json` records the exact source/configuration/runtime and
  accepted evidence hashes.

Source reviews `review-nuclear-nieves-tensor` and
`review-nuclear-nieves-fixed-state` are independent of numerical qualification.
The tensor observer's first compile failed only on a serializer name collision;
`build-name-repair-v1` preserves that failure and exact rename, independently
reviewed in commit cdaedd70.

The separate RPA dependency and RPA-on medium composition have their own
validation profiles; they are not included in this fixed-state no-RPA seal.
The independently qualified Coulomb potential is likewise a dependency, not
a full lepton correction. Optional QvalueShifter, target/model-table selection
beyond the recorded local branch, state/XML moving-boundary derivatives and
nuclear averages remain separate work. None is silently supplied by a zero or
a fitted factor. The native loose Coulomb-potential numerical profile must also
be distinguished from the converged potential before a full-model claim.
