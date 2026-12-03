# LocalFGM fixed-radius CCQE state average

The bounded C12 profile below is native validated. `models/nuclear_qel_local.py` implements a
pure JAX/x64 momentum and isotropic-direction average at a specified nuclear
radius. The [owning NewQELXSec expectation](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/REPORT.md)
uses this layer for the vertex-radius average and adds the high-energy
retained-removal and explicit held-state branches. Raw fixed-rule results
report unknown numerical error and require separate convergence checks.

The source contract is pinned GENIE `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`:
LocalFGM, NewQELXSec, QELUtils and LwlynSmithQELCCPXSec. GENIE and scanner sources
remain unchanged. The implementation composes the independently qualified
[native histogram quadrature](NUCLEAR_HISTOGRAM_QUADRATURE.md),
[fixed-state COM kernel](NUCLEAR_QEL_COM_PORT.md), and
[angular integral](NUCLEAR_QEL_ANGULAR_INTEGRAL_PORT.md).

## Measure and native averaging semantics

The result is a cross section in GeV^-2 per nucleus at fixed radius. Native
species multiplicity already enters the angular kernel and is not applied a
second time. The initial momentum azimuth integrates to one by axial symmetry;
its polar cosine has normalized measure dc/2. Momentum magnitude follows the
finite native ROOT histogram, with the exact uniform-in-bin measure and live
histogram normalization. A Gaussian quadrature approximates integrals against
that exact law; it does not define a fitted probability distribution.

When configured, deterministic momentum-dependent removal energy is
`Er(p)=sqrt(mi²+kFi²)+offset−sqrt(mi²+p²)`. The native positive-removal retry
conditions this magnitude measure on Er>=0 at the same radius. The code clips
partial bins at the exact moving endpoint and divides by that radius's full
positive-removal probability. It never conditions on whether the cross section
is nonzero. Native LocalFGM draws an independent isotropic direction; its
positive-Er retry does not change that directional law. The separate
Maxwell–Boltzmann replacement sampler remains outside this profile.

The ordinary NewQELXSec state average includes sampled states with zero angular
cross section. The fold therefore retains below-threshold zero contributions
and their lost angular fraction. This differs from state-dependent event
proposal/acceptance weighting. No event sampler, envelope or empirical
normalization is reproduced. Native high-energy handling, including the
zero-momentum state with a retained potentially random removal draw, is a
separate branch. Neither that branch nor full tune dispatch is promoted here.

## Live integration partitions

For a bound initial nucleon, q0-tilde positivity and Pauli blocking impose two
lab-lepton energy ceilings: `E+Eb−sqrt(mi²+p²)` and
`E+Eb−sqrt(mf²+kFpauli²)`. Their ordering changes at
`p_join²=mf²+kFpauli²−mi²`. The momentum rule splits the original bin measure
at this live join. Both pieces retain their original partial probability mass;
they are not separately normalized to one. The split cancels exactly for
polynomial test moments. On-shell or Pauli-disabled profiles bypass this join.

At each momentum, the initial cosine threshold is derived from
`s=Eb²−p²+2E(Eb−p*c)>(mf+ml)²`. Its clipped upper endpoint remains live in AD,
and the dc/2 quadrature retains the omitted fraction as zero. Additional
partitions resolve the native Q² floor entering the physical transfer interval,
the energy-ceiling intersections, and the simultaneous energy-ceiling/Q²-floor
intersections. Those last intersections follow a quadratic in initial cosine.
All endpoints, roots, partial masses and nodes remain parameter dependent.
No smoothing, stopped gradients or straight-through derivatives are used.

The standalone orientation map is sin² on each physical panel. The original
bounded profile uses the separately qualified beam-COM/log-Q² representation.
The owning fold also provides a shifted-transfer representation with
[exact azimuth moments](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/azimuth-derivation.md).
The independent native development projection instead uses a cubic polynomial
map in initial cosine, a cubic map of linear Q², and ordinary linear-phi Gauss
rules. Both call the same linked native point cross section; the adaptive
native oracle remains unchanged as an independent numerical reference.

`reference/nuclear_qel_local.cxx` exports native TH1 measures using narrow
private-header access to the existing nonvirtual ProbDistro function. It changes
no native layout, source or ABI. Each profile includes public `Prob` checks,
resolved nuclear registries and selected removal-energy key. The separate
fixed-rule reference inherits the unchanged adaptive oracle's native density
and interval methods. Fixed-rule error fields are JSON null, never fictitious
zero errors. Independent refinement supplies their numerical acceptance.

## Qualified bounded profile

The current bounded profile is C12 nu_mu, E=.8 GeV, r=1.3 fm,
pmax=1.0005 GeV, cutoff=.70037 GeV, SRC fraction .2 and removal offset .0317 GeV,
with momentum dependence, positive-removal conditioning, UseNuclearModel binding
and Pauli blocking enabled. It uses the resolved LS/Dipole/BBA07 provider.
Other targets, flavors and discrete profiles need separate folded evidence.
The parameterized raw API alone is not a qualification of those cases.

Momentum orders 32→64 per piece refine the value by 4.56e-8. All 42 integrated
form-factor/rate gradients refine within 7.07e-8 in the declared scaled metric;
the six nuclear/moving-coordinate gradients refine within 3.56e-6. The latter
include pmax, cutoff, SRC fraction, removal offset, energy and radius. These
numbers are standalone refinement evidence. The independent native campaign
also passed all 20 two-step derivative stencils: all six nuclear/moving controls
and four representative form-factor/rate controls. The largest scaled error is
6.73e-9 against the matching momentum rule and 3.56e-6 against the stronger
momentum rule, below the 5e-5 acceptance gate. Independent native angular-rule
gradient refinement is at most 2.86e-9. The scaled metric multiplies the absolute
derivative difference by `max(abs(parameter), .1)` and divides by the nominal
cross section; it is not a relative error on a potentially vanishing derivative.

The compositional form-factor bridge is explicit: the outer momentum and
orientation rules take no form-factor or rate parameters. Their weights and
boundaries are therefore independent of all 42 provider coordinates. Existing
source-locked native FF and angular-gradient evidence can be integrated against
these weights, provided every integrated gradient is refined. Representative
native integrated finite differences test normalization, vector,
axial and nonlinear provider controls. Every nuclear control and moving
boundary requires direct native finite differences; it is not covered by the
form-factor bridge.

The independent [source review](../../audit/full-port-execution-2026-10-31/review-nuclear-qel-local/REPORT.md)
found no new algebra or normalization defect in this declared fixed-radius
measure. It independently derived the simultaneous energy-ceiling/Q²-floor
quadratic and checked the partial masses, dc/2 threshold loss and invalid-state
propagation. That review explicitly leaves numerical acceptance to the native
campaign and does not extend the profile to exact root coincidences. The
completed numerical record is [sealed separately](../../audit/full-port-execution-2026-10-31/nuclear-qel-local/seal.json).

Histogram count cells, fill crossings, core-only endpoint-rounding restrictions,
positive-removal clip topology and degenerate roots retain the upstream
[conditional-measure domain](GENERAL_NUCLEAR_PORT.md). In particular, a fixed
HistogramSpec is not permission to vary pmax through an integer bin-count
boundary. Exact p=0 and tangential root geometry do not receive an ordinary
moving-boundary derivative claim. Malformed nuclear measures remain invalid
rather than being masked by a zero cross section.

The original adaptive native projection completed all 64 momentum nodes with
74,908,722 density calls and zero failures. Its nominal value is
`1.0930426367421532e-10 GeV^-2` per nucleus. The standalone momentum-order-32
result agrees within 1.20e-12 relative; the independently mapped fixed native
Q²/phi order-64/32 result agrees within 1.07e-11. The stronger momentum-order-64
result differs by 4.56e-8, consistent with the recorded outer-rule refinement.
The cache-only comparison and all 64 native receipt hashes are recorded in
`nuclear-qel-local/adaptive-comparison-v1/summary.json`. This nominal agreement
is complemented by the completed integrated finite-difference checks.

Four focused measure/status tests passed. An isolated process also reproduced
the nominal value and normalization derivative using only the installed pure
package, without GENIE, ROOT, XML or PDG runtime dependencies. The seal verifies
the native receipts, loaded images, source dependencies and processing hashes;
all earlier failed or underresolved numerical profiles remain preserved.

The native campaign preserves all earlier failed/unqualified pilots.
The first pilots showed slow convergence until the exact momentum join and
orientation boundaries were included; no physics measure or numerical gate was
changed to conceal those failures. Each native process/rule has source, binary,
XML, PDG, loaded-image and request/output identities. Jobs checkpoint atomic
completed cases and release the shared compute lock between bounded phases.

The [owning NewQELXSec qualification](../../audit/heading-closure-3-4-5-2026-11-12/heading05-localfgm/REPORT.md)
records the moving-shell vertex average, the continuous nominal R0 boundary,
native high-energy retained removal, the held state, and active native MB law.
Smith–Moniz, Nieves, other nuclear providers and complete tune qualification
have separate evidence requirements.

The [30-case prejoin-radius continuation](../../audit/continuous-campaign-2026-11-09/parallel-tranche/prejoin/REPORT.md) adds an opt-in `q0-forward` momentum split on the q₀-controlled side of the join. All 31 momentum-refinement, two-step radius-FD and retained-value gates pass at the failing radius and two nearby anchors, including the zero-join postjoin case. The center scaled radius gap falls from 7.46e-6 to 1.12e-10 against the unchanged 1e-7 gate. Default and earlier `pauli-forward` paths remain bit-identical on the regression matrix. The later owning qualification reuses these results.
