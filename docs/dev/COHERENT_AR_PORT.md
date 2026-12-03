# Alvarez–Ruso coherent-pion port

The first pure implementation covers sampled nuclear densities and the complex
eikonal pion wavefunction. The hadronic current, five-dimensional cross section,
finite observables and totals remain unfinished. This dependency implementation
does not qualify a named tune.

The pinned reference is GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, particularly
`ARSampledNucleus.cxx`, `AREikonalSolution.cxx`, `ARConstants.cxx`,
`AlvarezRusoCOHPiPDXSec.cxx` and `IntegrationTools.cxx`. The numerical equations
and conventions are attributed to the GENIE Alvarez–Ruso implementation by
Daniel Scully and Steve Dennis, based on the Alvarez–Ruso model. GENIE remains
read-only. No upstream response asset or event sample is imported.

## Configuration and explicit inputs

The current `AlvarezRusoCOHPiPXSec::LoadConfig` reads the integrator only. Its
old physics parameter reads are commented out; `ARConstants` supplies literal
physics coefficients and PDG masses. `UseLookupTable` is declared in XML but is
unread by this path. These facts are recorded with source hashes in the
[source plan](../../audit/full-port-execution-2026-10-31/coherent-ar/source-v1/plan.json).

The integrator's `gsl-integration-type`, `gsl-max-eval`,
`gsl-relative-tolerance` and `split-integral` are numerical/discrete controls,
not fitted continuous physics inputs. Their complete cross-section integration
has not been ported here. No zero XML derivative is inferred from missing
runtime use.

The pure kernels accept nuclear radius, diffuseness, maximum radius, mean square
centre correction, hbar, nucleon/pion/Delta masses, rho0 and fStar explicitly.
All continuous leaves remain in the JAX graph. Native A-dependent geometry is a
discrete factory; its returned geometry can be supplied independently. This
low-level exposure is not native validation of varying the internal constants.

## Measures and numerical policies

Nuclear lengths use fm and densities use fm^-3. Eikonal pion energies and masses
use fm^-1, preserving the native `hbar=0.19733 GeV fm` convention. The wavefunction
is complex and dimensionless. The matter density and density of nucleon centres
are separate outputs. The optical path uses the density of centres multiplied
by Z/A and N/A separately.

The harmonic-oscillator normalization retains the literal finite-radius native
formula. Its tail term is not the exact mathematical finite-radius integral;
silently replacing it would change the reference model. Fermi-liquid density
normalization uses live pure Gaussian integration with a caller-supplied rule.
Its refinement is a separate check.

The optical path retains the native 20-point, ten-decimal Gaussian abscissas,
paired weights and sequential pair accumulation. Replacing this rule with
full-precision `leggauss(20)` would define a distinct numerical profile.
The final pion mass follows CC/NC, while the optical self-energy uses a charged
pion with the native kinetic-energy shift. The Oset effective-energy clipping
and its final-pion-mass polynomial are preserved.

Malformed inputs return `INVALID_INPUT`; the pion threshold, reversed optical
path and nonfinite internal domain return unqualified values. Valid raw outputs
have domain status `OK` and gradient status `UNQUALIFIED`. No error estimate or
general geometry/physics-parameter derivative acceptance is manufactured.

## Bounded dependency qualification

The isolated observer calls unchanged native public density and wavefunction
methods. It constructs the parent-based wavefunction object explicitly; the
unused native nucleus-only constructor leaves the parent pointer uninitialized
and is not a valid observer route. The observer exports resolved XML, constants,
sampling and loaded runtime images in every fresh process.

The [dependency seal](../../audit/full-port-execution-2026-10-31/coherent-ar/dependencies-seal-v1/seal.json)
verifies seven native vectors and108 rows. The48 radial density cases cover
A=4,7,12,16,20,40,56,208 at six radii. Twelve complex wavefunction cases cover
C12/Ar40 and CC/NC. The144 compared real scalars agree within1.754e-13 on the
recorded component scale. Fermi normalization128→256 refinement is9.09e-15;
native sampled-node absolute agreement is3.56e-15 fm.

Four regular C12/Ar40 CC/NC wavefunction points have radius, cosine and energy
finite differences at two steps:24 complex derivatives (48 real components),
maximum scaled error1.044e-9. These are derivatives of the declared discrete
native20 optical-path profile. They do not certify varying internal physics
constants, arbitrary geometry, threshold/clamp ties or vacuum limits. Five
focused tests and four isolated value/JVP/VJP cases pass without GENIE/ROOT.

The first comparison exposed a normalization-rule convention error: the shared
Gauss rule is on[0,1], whereas the initial Fermi mapping assumed[-1,1]. The failed
comparison is retained in dependencies-v3. The correction and independent review
are recorded in [the repair bridge](../../audit/full-port-execution-2026-10-31/coherent-ar/normalization-rule-repair-v1/result.json);
the successful native vector was reused with identical requests/runtime. A prior
comparison-only list/array failure and initial missing C++ header build failure
are also retained. No failed evidence or numerical gate was replaced.

The four-diagram hadronic current and direct fivefold density are implemented as
unqualified prototypes and are under a separate native point/coordinate campaign.
Their wrapper X/Y support and full finite/total observables remain unfinished.
The native wavefunction history cache (1e-10 fm^-1 energy tolerance) must remain
separate from fresh/current-state dependence. Optional unsplit native integration
also has an uninitialized `d4Xsec_dEldThetaldOmegapi::fFactor`; it is not a valid
numerical-total reference. Default split integration uses a different nested
adaptive/stochastic procedure and remains unqualified.
