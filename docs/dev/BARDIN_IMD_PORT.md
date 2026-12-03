# Bardin inverse-muon-decay radiative spectrum

Two bounded numerical profiles are now qualified; broader model composition remains open. `models/bardin_imd.py` expresses the
pinned native BardinIMDRadCorPXSec algebra in scalar JAX/x64 functions; use `vmap`
for batches. `models/bardin_integrals.py` supplies deterministic native-y bins,
full-support integrals and outgoing-muon-energy spectra. These functions do not
yet constitute a qualified complete model or tune component.

The source identity is GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.
No continuous physics XML parameter is read by Bardin's density. The configured
integrator and its numerical tolerance/type/evaluation cap are separate controls.
Compiled electron/muon masses, GF and alpha are explicit low-level inputs, not
invented XML coordinates. The PDG final-lepton mass in KPhaseSpace remains a
separate input from the compiled muon mass in the radiative expression.

## Native mathematical and numerical contracts

The native helper named `Li2(z)` integrates `log(1-z*t)/t` over `[.01,.99]`.
Its sign differs from the standard dilogarithm, and its endpoints are truncated.
The port preserves this integral, along with the literal decimal polynomial
coefficients in the native implementation. It does not substitute the standard
dilogarithm or rationalize those decimal coefficients.

Native Li2 uses a GSL adaptive rule with absolute tolerance 1 and relative
tolerance 1e-4. The first implementation computes a converged fixed Gaussian
approximation to the same truncated integral. Agreement with that mathematical
target and agreement with native GSL's numerical result are distinct checks.
The1,296-point boundary matrix has no support mismatch, but the converged
integral differs from the loose native rule by up to2.56e-8, exceeding the
predeclared2e-8 budget. The separately named `native_qk31` profile reproduces the native numerical
procedure; the converged default and unchanged budget remain explicit.

The independent native-rule observer identifies QK31, with either one panel or
one midpoint subdivision in the sampled physical argument domain. The pure
`bardin_quadrature` helper reproduces302 saved helper values within3.28e-16 and,
in the explicit current production profile, all1,296 densities within4.91e-16. Its
conditioned decision guard excludes derivatives near the numerical mesh switch
and for tiny arguments; it does not change values. The guard is conservative
empirical evidence, not a rigorous libm bound. A native-profile integral must
split at the live image of that mesh switch, including its energy/mass motion.

The physical profile is muon-neutrino CC inverse muon decay. Native
`ValidProcess` returns true unconditionally, but this does not establish a
physical model for other probe processes. The pure density rejects undeclared
probes. The cross section is per electron, multiplied by an explicit integer
electron count; the native target count is Z unless its free-electron bit is set.

Support is the intersection of strict above-threshold kinematics, KPhaseSpace's
native-y limits and the internal Bardin limits after the native `y -> 1-y`
conversion. The latter includes the `1-1e-5` upper guard. The implementation
retains that comparison order for floating-point endpoint behavior. Physical
zeros are distinct from malformed numeric inputs. Negative first-order rates
are retained rather than clipped to zero.

## Integral and observable measures

The native density is `dσ/dy_native` in GeV^-2, where
`y_native = 1-E_mu/E_nu`. The outgoing-muon energy includes its rest energy;
`dσ/dE_mu = (dσ/dy_native)/E_nu` has units GeV^-3. Finite energy bins transform
their moving endpoints into native y before integration.

Radiative degrees of freedom have already been integrated in this density.
Its one-dimensional energy spectrum does not supply a delta distribution in
muon angle. No angular distribution or double differential projection is
invented here.

The deterministic integrator clips to the exact live support and uses a cubic
endpoint map with fixed Gauss nodes. Physical and user boundaries remain in AD.
Refinement of values and derivatives is required; a raw rule has no automatic
acceptance. Native IMDXSec's adaptive total is checked separately. Its cloned
interaction loses the free-electron bit, so the total-provider multiplicity is
the target Z even for an original per-electron differential request.

## Evidence and open work

The [initial audit](../../audit/full-port-execution-2026-10-31/bardin/source-v1/findings.json)
and [independent source review](../../audit/full-port-execution-2026-10-31/review-bardin/source-review.json)
cover the formula, support and measures. The 63-point initial pilot reaches
7.94e-11 maximum scaled native disagreement. Five tests pass for the independent
truncated-integral identity and derivative, live-bin normalization/derivatives,
empty/invalid support, multiplicity and energy conversion.

The initial broad harness used proton PDG2212 where Interaction::IMD expects
the hydrogen ion PDG1000010010; GENIE resolved the invalid target to Z=0.
Those failed records are retained, and corrected runners assert the resolved
target charge. The native text parser also rejects subnormal tokens around
exact zero; that outside-support sentinel now uses the smallest normal value.
ULP tests at actual physical boundaries remain unchanged. Five valid pure
integral calculations from that harness are reused with source-hash checks;
invalid native batches are not accepted.

Native energy finite differences at18 interior points pass both endpoint-aware
step sizes, with maximum scaled discrepancy2.06e-6 and3.09e-7; y derivatives
also pass the saved two-step check. The original E-scaled stencil crossed too
much curvature near a support boundary and remains preserved as failed evidence.
The six converged-integral profiles pass64/128-order refinement at2.38e-9 in
value and3.23e-9 in scaled derivatives. Each of the six profiles now passes all three kinematic-coordinate checks at
two native FD steps. Maximum scaled errors are1.13e-8 for the converged profile
and1.14e-8 for native_qk31. The native numerical-profile refinement is2.37e-9
in value and3.03e-9 in scaled gradients.

The [bounded seal](../../audit/full-port-execution-2026-10-31/bardin/seal.json)
verifies 160 native configurations and 23,389 rows, runtime/configuration identities,
source bridges and 18 isolated eager/JIT/JVP/VJP cases. Independent review
recomputes all 36 finite differences per numerical profile and verifies the
unchanged imported leptonic helper against earlier evidence.

Native IMDXSec scalar totals differ by at most 4.85e-5 within the declared 5e-4
comparison budget. The observer does not provide actual adaptive status, evaluation
count or estimated error; this is not a native adaptive-convergence certificate.
The native total's lost free-electron flag remains explicit.

Raw density/integral APIs still require per-profile refinement and branch-aware
derivative interpretation. Global checked dispatch, broader numerical domains,
finite-energy observable qualification and complete tune composition remain open.
No full inclusive port or complete tune is qualified by this slice.

## Source-domain helper and owning-integral observations

The [source-domain common profiles](COMPILED_BARDIN.md) add checked outgoing
energy spectra and bins and separate physical support, restored-count native
cuts and literal-count compatibility. At active points the five helper
arguments stay in the analytically bounded physical interval. An independent
continuum envelope for the two half-panel errors and a fresh installed
helper observation cover the broader argument domain. The first-panel mesh
decision retains its numerical tie guard.

The native owning-total observer records ROOT status, error and callback
counts from a same-value, source-equivalent replay using the resolved
integrator registry. Direct owning scalars and explicitly restored-bit
replays remain separate. The replay observed non-success on some capped
adaptive and non-adaptive runs even though the owning provider returned a
finite scalar. The owning API does not return those diagnostics itself.
