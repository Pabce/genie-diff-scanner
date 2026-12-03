# Weak resonance extension

The completed dependency profile is `models/res_weak_helicity.py`: CC, NCp
and NCn helicity amplitudes for all 18 native FKR resonances. Its output ordering
is minus1, plus1, minus3, plus3, 0minus, 0plus. The 558 nonzero polynomial
coefficients are exact spin/isospin algebra extracted from pinned native source;
lambda, nine FKR field values and sin²(theta_W) remain live numerical inputs.
This representation is not interpolation of cross-section predictions.

`scripts/derive_res_weak_helicity.py` uses a restricted arithmetic AST evaluator,
asserts degree <=2 in lambda, degree <=1 in sin²(theta_W), and linearity in FKR
fields. The source hashes and every native local/amplitude assignment appear in
[`helicity-source/correspondence.json`](../../audit/full-port-execution-2026-10-31/weak-res/helicity-source/correspondence.json).
The independent C++ reference invokes unchanged native `Compute` methods, without
the extractor or generated coefficients. Its 1890 basis/random input rows
(11340 amplitude values), two WeinbergAngle finite-difference steps, and 432
lambda derivative rows pass. The maximum scaled value residual is 1.06e-15;
maximum scaled Weinberg derivative residual is 9.94e-10. Five focused tests
pass in 1.35 seconds, including polynomial-origin derivatives and JVP/VJP.
Receipts live in `weak-res/helicity-v1/`.

The free cross-section profile `models/res_weak.py` now implements native
`ReinSehgalRESPXSec/NoPauliBlock` CC/NC for all 18 resonances, both nucleons and
all six neutrino signs/flavors. `density` returns d²σ/(dW dQ²) in GeV^-5;
`integral` returns σ in GeV^-2, optionally over a W bin. They are per free
nucleon. Constants, resonance masses/widths and tau tables are separate explicit
inputs. There are ten active XML coordinates for each current, twelve unique
coordinates across CC/NC; every one has native two-step derivative checks.

The implementation preserves these source conventions:

- Weak FKR factors use the hit-nucleon mass and oscillator exponent
  `0.5-index`; accepted EM factors use W and a different exponent.
- Native RS Delta resonances use the radiative `BreitWignerLGamma` line shape,
  while normalization still integrates ordinary `BreitWignerL`.
- `BWNorm` uses native Simpson counts. The pure kernel recomputes all moving
  endpoints, nodes and normalization values, and rejects stale prepared counts.
  Ordinary derivatives require a fixed count cell **and** no Simpson-node
  crossing of a pion branch point. These are separate restrictions.
- RS tau reduction factors are explicit fixed native tables, including Spline's
  zero-neighbor rule and the return to one at/above the last knot. Missing or
  malformed assets are invalid even when the requested energy is below threshold.
- Phase-space, Wcut and width caps are integrated explicitly. The native cap
  chain applies the general-width cap to N=0 resonances too. No normalization
  fit, smoothed cut or frozen parameter-dependent cache is used.

[`rs-qualified-v1/summary.json`](../../audit/full-port-execution-2026-10-31/weak-res/rs-qualified-v1/summary.json)
records 432 density points, six total derivative cases and 150 additional
flavor/threshold checks. Maximum relative density/total residuals are 7.21e-15
and 3.19e-10. All twelve XML coordinates pass two native finite-difference steps:
maximum scaled density/total derivative residuals are 1.59e-8 and 1.37e-5.
Total values and derivatives refined from order 48 to 80 by at most 5.26e-14
and 1.42e-13. An initially larger width step crossed a native moving Simpson
node's pion threshold; the failed attempt and exact branch-cell diagnosis are
preserved in that directory. Final width steps stay within the local smooth cell.
This evidence does not assign ordinary derivatives at those branch transitions.

[`total-refinement-v1/summary.json`](../../audit/full-port-execution-2026-10-31/weak-res/total-refinement-v1/summary.json)
adds 144 totals across all resonances, four current/nucleon/sign combinations and
Wcut=1.7/2.8 GeV. Standalone order 48→80 refinement is at most 5.65e-12;
unmodified native totals agree within the declared 3e-6 gate, with worst
residual 6.92e-7. Tightening native tolerance does not remove the four worst
P33 residuals: its original integration interval contains an interior density
cut. A separate, source-equivalent native profile clips Wcut to the exact
P33 cap 1.713 GeV and agrees within 2.98e-13. The original and clipped native
results remain distinct in
[`native-tolerance-refinement.json`](../../audit/full-port-execution-2026-10-31/weak-res/total-refinement-v1/native-tolerance-refinement.json).
The tighter clipped comparison is not a claim of unmodified-integrator parity.

Twelve focused tests pass, including invalid inputs, open zero-domain
derivatives, tau tables, stale counts, W-bin additivity and JVP/VJP. Eight
clean-environment standalone cases pass eager/JIT/JVP/VJP without native imports,
processes, images, environment or reference-file access; see `weak-res/standalone/`.
An independent review found the native `TSpline3::FindX` interval at an exact
interior tau-table knot is the preceding interval. The correction uses that
interval for the asymmetric zero-neighbor rule, with independent native custom
table values, an exact first-nonzero-knot derivative regression, eight passing
RS tests and an unchanged native tau-total bridge in
[`tau-knot-v1/summary.json`](../../audit/full-port-execution-2026-10-31/weak-res/tau-knot-v1/summary.json).
Earlier off-knot values and XML derivatives remain in scope; those historic
receipts are not relabeled with the corrected source hash. BSKLN does not call
the tau-table helper.
A subsequent validity-only change makes a plain Python `RES-Omega=0` input
return NaN consistently instead of raising before the validity mask. The
nonzero division and its XML derivatives are unchanged; the nine-test native
fixture/AD bridge is recorded in
[`omega-zero-v1/summary.json`](../../audit/full-port-execution-2026-10-31/weak-res/omega-zero-v1/summary.json).

Native cache identities bind active XML precedence, loaded libraries, immutable
requests and outputs. The total-refinement identity also includes the parent
`ReinSehgalRESXSecWithCacheFast` implementation explicitly; this extends the
source closure of the earlier point/derivative receipts without changing any
native binary, source or input.

`models/res_bskln.py` adds free CC/NC BSKLN densities and deterministic totals,
with intrinsic finite charged-lepton masses, all 18 resonances and all six
neutrino flavors/signs. Units remain GeV^-5 for d²σ/(dW dQ²) and GeV^-2 for
totals. Its named profiles are Berger–Sehgal `NoPauliBlock` with MiniBooNE
form factors, Sarita–Schwinger Type I and Type II, an explicit dipole-selector
profile, and a diagnostic completed Kuzmin–Lyubushkin–Naumov profile. Vector
and axial choices remain distinct static inputs. BSKLN uses ordinary
`BreitWignerL` for every resonance and its own massive lepton currents and BRS
pion-pole terms; it does not call the RS tau-table prescription.

The advertised native KLN `NoPauliBlock` configuration fails construction:
eight required newer BSKLN registry entries are missing. `KLN-completed`
explicitly supplies those entries from Berger–Sehgal `Default` in memory.
Its evidence does **not** qualify the unresolved advertised configuration.
Likewise, `BRS-Dipole` explicitly disables the four alternative form-factor
selectors. No GENIE XML or native source was modified.

[`bskln-qualified-v1/seal.json`](../../audit/full-port-execution-2026-10-31/weak-res/bskln-qualified-v1/seal.json)
collects the five profile receipts: 2160 primary density points, 30 total
derivative cases, and 750 additional flavor/threshold checks. All 19 unique
continuous XML controls are exposed; the five profiles have 84 distinct
profile/control columns, each checked at two native finite-difference steps.
The maximum relative density/total residuals are 3.75e-13 and 1.43e-9;
maximum scaled density/total derivative residuals are 5.56e-8 and 1.37e-5.
Order 48→80 refinement changes total values and derivatives by at most
5.94e-15 and 3.51e-14. The KLN native integral requires tolerance 1e-10 for
stable finite differences; the preserved 1e-8 failure and independent
1e-10/1e-11 comparison appear in `bskln-tolerance-v1/`.

The source/registry audit in
[`bskln-source/parameter-dispositions.json`](../../audit/full-port-execution-2026-10-31/weak-res/bskln-source/parameter-dispositions.json)
distinguishes conditional and inactive inputs. The native BSKLN weak rate uses
the compiled Fermi constant even though it reads `FermiConstant` and
`FineStructureConstant` into unused members; explicit overrides leave native
results unchanged. Type II XML writes `CA50`, while the consumer reads
`RES-CA50` and inherits 1.2. Similarly, `cII` is distinct from the consumed
`GAcII`. Optional `RES-Mb` is active in Type II and locally inactive at Type I's
`GAcII=0`; it is not globally discarded. Constants and PDG/resonance assets
are separate explicit numerical inputs.

The BSKLN native profile requires an open physical CC angular interval:
exact physical Q² endpoints and floating-point ties can produce native
effective-current 0/0. Interior configured Q²-floor endpoints remain supported.
The 54-case domain audit separates 44 regular cases from ten such excluded
endpoints. A further 540 native charge/isospin cases cover the opposite hit
nucleon branch, and twelve forbidden N* endpoint cases verify native exact
zero values and zero reverse derivatives. The implementation preserves the
native early charge/isospin rejection before evaluating undefined inactive
currents. Empty integration panels similarly avoid evaluating inactive
singular expressions. Fixed Simpson-count cells and moving-node pion-branch
restrictions remain as for the RS normalization dependency.

Eleven focused BSKLN tests and twelve clean-environment eager/JIT/JVP/VJP
cases pass. The final early-zero change has a byte-exact unchanged-active-
branch bridge for the three alternative-profile derivative receipts, with
fresh boundary tests and final standalone source hashes. The BRS and completed
KLN processing were replayed against immutable cached native responses.
Historical failed attempts and their original source identities are retained.

These free RS/BSKLN slices do not complete P14. Nuclear folding, SPP routing,
coherent nonresonant amplitudes and remaining resonance configurations remain
separate work. The sealed helicity adapter and accepted C12 EM modules are
unchanged by these extensions.

The legacy `ReinSehgalSPPPXSec/Default` route has now been checked directly.
Construction fails at the missing `UsePauliBlockingForRES` read in its selected
`ReinSehgalRESPXSec/Default` child; that child configuration also lacks an
integrator by source inspection. An explicit diagnostic parent registry
selecting the child's `NoPauliBlock` configuration constructs successfully, but
all 126 no-skip rows return zero: the SPP state fails generic kinematics and the
RS child requires a resonant process. The 504-row predicate audit varies the
two skip flags separately, across all 14 channels and three lepton flavors.
Positive results require the explicitly labeled skip-both diagnostic.

[`spp-predicate-v2/summary.json`](../../audit/full-port-execution-2026-10-31/weak-res/spp-predicate-v2/summary.json)
also records 378 diagnostic composition checks. `models/res_spp.py` exposes
only this numerical composition helper: an unselected resonance sum uses the
PDG two-body Nπ branching fractions and isospin weights, while a selected,
listed resonance bypasses both weights. An unlisted selection returns zero;
ordered duplicate list entries are retained. This helper does not repair or
qualify the unresolved native route. Legacy cached energy totals, including
their knot construction, evaluation cap and stochastic node integrations,
remain a separate unimplemented numerical profile. The earlier failed global
selector attempt is retained in `spp-predicate-v1/`; the successful diagnostic
uses an isolated parent registry and changes no native files.

GENIE source: `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`,
`Physics/Resonance/XSection/RSHelicityAmplModel{CC,NCp,NCn}.cxx`,
`ReinSehgalRESPXSec.cxx`, `BSKLNBaseRESPXSec2014.cxx`,
`Framework/ParticleData/BaryonResUtils.cxx`, `Framework/Utils/BWFunc.cxx`,
`Framework/Numerical/Spline.cxx`. Spin/isospin equations are due to the GENIE
Collaboration and Costas Andreopoulos; the BSKLN source credits its additional
authors in the native header. GENIE/scanner and accepted C12 source stay unchanged.
The scope above consists of named free RS/BSKLN profiles, not blanket
qualification of every resonance configuration.

The free `MKSPPPXSec2020/NoPauliBlock` angular profile now has independent
native value and XML-derivative evidence in
[`mk-angular-seal-v1/seal.json`](../../audit/full-port-execution-2026-10-31/weak-res/mk-angular-seal-v1/seal.json).
The pure JAX implementation retains coherent complex resonant and nonresonant
amplitudes, helicity phases and interference, all 18 listed resonances, all
14 pion-charge channels and the source's massive CC currents. The selected
providers are `MKFFCC/Default` and `MKFFEM/Default`, using `Galster/MK` and
`DipoleAxial/MK`. Their shared XML coordinates remain linked to the parent
controls; internal PDG masses, widths and Nπ branching fractions are separate
explicit inputs. The native construction and active XML/runtime namespace are
recorded for each immutable native configuration.

Sixty angular native points cover all channels and six neutrino signs/flavors;
the largest relative difference is 7.55e-14. The derivative campaign checks
29 unique XML controls at two finite-difference steps, across 32 four-dimensional
points and four explicitly pion-integrated W/Q² densities. Its maximum scaled
derivative error is 3.19e-7. The pion-cosine quadrature refinement from 32 to 64
nodes changes values by at most 1.11e-14 relative and scaled derivatives by
1.80e-9. A further 252 single-resonance points and 140 author-prescription/azimuth
points pass, including 28 exact four-azimuth Fourier integration checks. The
alternative `UseAuthorCode=true` prescription has value evidence only; its XML
derivatives are not promoted. Six focused tests and ten native-free
eager/JIT/JVP/VJP cases pass.

`density` returns d³σ/(dW dQ² dcosθπ) when `phi=None`, and
d⁴σ/(dW dQ² dcosθπ dφπ) when a pion azimuth is supplied.
`inclusive_density` explicitly integrates the remaining pion cosine and
returns d²σ/(dW dQ²). All three use GeV^-5 per free hit nucleon, with angular
coordinates dimensionless and φ measured in radians. The pion angles and
currents use the source's isospin-mean nucleon and pion masses. There is no
extra 2π in the three-dimensional or pion-integrated result.

Qualification is local to the recorded regular angular domains and named
provider choices. Singular currents, endpoint ties and parameter singularities
are excluded. The exact final-CM-momentum equality repair has an explicit
unchanged-interior source bridge, and the final module-docstring update has
an executable-AST identity bridge. Pointwise zero derivatives of `MK-WMax`
and the background switching endpoints do not qualify moving W-integral
boundaries. Full W/Q² totals and outgoing-lepton bin projections have separate
qualification records below. Alternative form-factor providers, nuclear/Pauli
folding and cached energy-spline totals remain separate work. Native fresh SPP totals bypass `MK-WMax`
and use a distinct integrator `Wcut`; the observed NC total square-root
failure is not silently continued by the supported-density profile.

MK source attribution: GENIE `MKSPPPXSec2020.cxx`, `KPhaseSpace.cxx` SPP_iso
methods and the selected MK/Galster/axial providers at the pinned commit above.
The native headers credit the GENIE Collaboration, I. Kakorin, V. Naumov,
M. Kabirnezhad and C. Andreopoulos. This transcription adds no native callback
or runtime dependence on GENIE, ROOT or their XML files.

The subsequent [massless-current source bridge](../../audit/full-port-execution-2026-10-31/weak-res/mk-massless-current-v1/summary.json)
resolves the native identities `kl=k2`, `ap=0` and the absent scalar-helicity
normalization equal to one before differentiation. The physical massless
branch has `k2>0`. This removes inactive square-root 0/0 derivatives when W or
Q² moves; every previous CC expression is unchanged. Twelve independent
two-step native coordinate derivatives pass (maximum scaled error 4.74e-8),
and all prior NC XML groups agree with the sealed value/Jacobian fixtures
to 2.07e-14 relative and 3.89e-13 scaled respectively. The original source,
failed moving-node reproduction and source identities are retained. This
repair does not change the distinct unsupported native NC total geometry.

The advertised MK `Default` configuration remains unresolved. Its bounded
[native construction audit](../../audit/full-port-execution-2026-10-31/weak-res/mk-default-construction-v1/summary.json)
fails at the required `UsePauliBlockingForRES` read, and source/XML inspection
also finds no `XSec-Integrator`. The named `NoPauliBlock` configuration used
above supplies the required controls; no native XML is repaired or overridden
to make the advertised `Default` appear qualified.

The [MK outgoing-lepton point projection](../../audit/full-port-execution-2026-10-31/weak-res/mk-projection-v1/summary.json)
integrates both pion angles and uses the mean nucleon mass from native
`SPPEventGenerator`, which temporarily puts the struck nucleon on that mass
shell. It returns d²σ/(dE′ dcosθ_l) in GeV^-3 per free hit nucleon. Its Jacobian
is `2 M E p′/W`; division by `2π` converts to a per-steradian density.
Twelve native isobar-boost comparisons cover all six neutrino signs/flavors
and both currents. Projected values agree to 7.52e-14 relative, and the
independent numerical inverse Jacobian agrees to 6.39e-9. Four projected
fixtures preserve the prior 29-control native XML derivative evidence, with
maximum scaled change 3.50e-12. Three focused tests and three isolated
native-free eager/JIT/JVP/VJP cases pass. Exact zero outgoing momentum is
excluded because the coordinate map is not invertible there; finite points
outside physical support return zero and malformed inputs return NaN.
This is a point density. Finite energy/angle bins and full W/Q² integrals
remain separately named numerical profiles with their own closure evidence.

The bounded [full-integral XML campaign](../../audit/full-port-execution-2026-10-31/weak-res/mk-quadrature-v3/xml-summary.json)
qualifies two distinct deterministic operators in `res_mk_integrals.py`:

- CC `native_total` integrates the fresh native SPP integrand with both native
  skip bits, a separate integrator `Wcut`, and inactive model `MK-WMax`.
- NC `supported_integral` integrates the ordinary supported density, retains
  `MK-WMax`, and declares the analytic massless Q² lower limit zero. The literal
  pinned native NC total has negative roundoff-scale Q² limits and undefined
  square roots; `native_total` explicitly rejects NC. This supported-density
  operator is not promoted as the failing native GSL total.

The XML fixtures use E=1.5 GeV, integrator `Wcut=1.7` GeV and model
`MK-WMax=1.55` GeV. All 30 distinct XML coordinates (29 model/provider controls
and the integrator cutoff) pass two independent native finite-difference steps;
the maximum scaled derivative error is 1.70e-7. Native inactive coordinates
are retained as such for each current. The independent C++ oracle constructs
its own Gaussian nodes and calls native XSec, including live overridden
geometry; production contains no native callback. Uniform 24→40 rules refine
the two values by at most 4.99e-9 and scaled XML derivatives by at most 8.55e-8.
These are refinement observations, not rigorous error bounds.

The [42-case domain campaign](../../audit/full-port-execution-2026-10-31/weak-res/mk-integral-domain-v2/summary.json)
covers all 14 pion channels, six neutrino signs/flavors, and open below- and
near-threshold cases at the explicit recorded energies. Native order-24
agreement is within 1.21e-11 relative, and 24→40 value refinement is within
6.84e-9. This does not establish arbitrary-energy or alternative-provider
coverage. The return unit is GeV^-2 per free hit nucleon. Numerical order
defaults do not carry an automatic convergence certificate.

The separate [GSL observation](../../audit/full-port-execution-2026-10-31/weak-res/mk-total-pilot-v1/native-total-pilot.json)
retains the native CC adaptive result and its status/error/evaluation count,
its agreement with actual native `Integral`, and the failed NC observation.
The deterministic XML qualification does not certify all native GSL settings
or the optional energy-spline cache.

An artificial quadrature knot exactly coincident with a live background
boundary initially gave an incorrect derivative despite correct values. The
original source and mismatch remain in `mk-integral-topology-v1`. The repair
removes only redundant artificial knots and gives absent cuts the endpoint's
tangent. Independent analytic polynomial JVP/VJP tests cover both sides and
exact coincidences. [Fresh native differences](../../audit/full-port-execution-2026-10-31/weak-res/mk-integral-topology-native-v2/summary.json)
at three such XML coincidences pass with maximum scaled error 1.46e-9.
All six nominal rules retain bitwise-identical values and all 30 derivatives
in the [source bridge](../../audit/full-port-execution-2026-10-31/weak-res/mk-quadrature-v3/nominal-source-bridge.json).
Coincident independent physical discontinuities, such as two equal active
hard upper cutoffs, are not granted an ordinary derivative by this repair.

The independent [total source and receipt review](../../audit/full-port-execution-2026-10-31/review-mk-integrals/review.md)
checks the declared native profiles and retained physical boundary terms;
its scope excludes the pending full-bin campaign. Four
[isolated execution cases](../../audit/full-port-execution-2026-10-31/weak-res/mk-integrals-standalone-v1/summary.json)
also pass eager/JIT values and JVP/VJP transport with GENIE/ROOT environment,
files, imports and child processes excluded. They cover CC and NC total
operators, an NC bin and a two-branch tau CC bin. Their deliberately coarse
rules are execution proofs, not numerical convergence certificates. Cold
case timings include compilation and are not warm evaluation benchmarks.

The [outgoing-bin XML campaign](../../audit/full-port-execution-2026-10-31/weak-res/mk-bins-xml-v1/summary.json)
now qualifies three explicit E=5 GeV bins of the ordinary supported density:

| Probe/current, native pion channel | E′ interval (GeV) | cosθ_l interval | Final uniform rule |
| --- | --- | --- | --- |
| νμ CC, channel 2 | [4,4.3] | [0.985,0.999] | 40 |
| νμ NC, channel 4 | [4,4.3] | [0.985,0.999] | 40 |
| ντ CC, channel 2 | [1.8,4.5] | [0.998,0.9995] | 64 |

All 29 model/provider XML coordinates pass both native finite-difference
steps, with maximum scaled error 1.13e-6. Here the scale is
`max(abs(parameter),1e-4)/max(abs(bin_value),1e-25)`. The independent native
adapter constructs the E′/cosine geometry and quadrature itself and calls
the native pion-angle density. The massive tau case retains both physical
energy roots of the fixed-W/cosine map.

The [final refinement](../../audit/full-port-execution-2026-10-31/weak-res/mk-bins-refined-v1/summary.json)
uses 24→40 for the muon bins and 40→64 for the tau bin. Maximum relative
value refinement is 1.56e-8 and maximum scaled gradient refinement is
4.83e-7. The earlier tau 24→40 gradient result failed the declared gate;
that result and the targeted higher-order diagnostic are preserved. No
tolerance was relaxed. Return values are finite integrals in GeV^-2 per
free hit nucleon, not energy/angle averages. These fixtures do not qualify
arbitrary bin shapes, energies, numerical orders or nuclear targets.

Independent constant-integrand tests reproduced and repaired half-tangents
of mapped artificial cuts at both energy/cosine bin endpoints, with the
original failures retained in `mk-mapped-topology-v1`. At the removable
artificial W knots, continuity is required only across that artificial split;
the distinct moving physical background jump remains present with its boundary
term. The helper's current `continuous_panels` name/docstring must be read in
that restricted sense. Exact coincidences of independently moving physical
discontinuities and genuine massive-root tangencies remain outside ordinary
derivative qualification.

The [combined seal](../../audit/full-port-execution-2026-10-31/weak-res/mk-integral-seal-v1/seal.json)
binds these bounded total/bin operators to native requests, active XML
precedence, loaded libraries, source hashes, 13 focused tests and the four
isolated execution cases above. The 24-bin value-only flavor/channel extension
is still in progress and is excluded from this seal. Historical `seconds`
fields in the early bin pilot measure the value phase only; they exclude the
Jacobian work and are not complete operator benchmarks. The final tau64
record reports its separate full elapsed time.


The separate [MK finite-bin value-domain extension](../../audit/full-port-execution-2026-10-31/weak-res/mk-bin-domain-v1/summary.json)
now passes 24 explicit bins: all 14 pion channels at the muon sign, selected
electron/tau cases covering all 6 signed flavors, and 2 below-threshold tau
zeros. Nonzero bins are at E = 5 GeV; the zero bins are at E = 2 GeV. The maximum
native relative discrepancy is 6.54e-12 and 24→40 value refinement is 3.42e-7.
This extends values only; the existing three-bin XML/gradient qualification
retains its narrower fixtures and tau order 64. The
[docstring source bridge](../../audit/full-port-execution-2026-10-31/weak-res/mk-integral-seal-v1/docstring-source-bridge.json)
proves that clarifying continuity across artificial knots changed no numerical
AST. Moving physical jumps remain present.
