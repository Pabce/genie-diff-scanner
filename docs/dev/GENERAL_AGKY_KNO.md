# General AGKY histogram and KNO joining

The general kernels keep separate AGKY hadronizer, KNO join, and DIS parameter
consumers. They do not alter the retained C12 kernels. The hadronizer has 37 XML
coordinates: 12 shape controls, 24 low-multiplicity weights, and its Wcut. The
join adds its own Wcut and NRB-EM-XSecScale. Coupling identically named consumer
coordinates is an explicit XML alias decision, rather than an assumed identity.

`agky_kno.multiplicity_histogram` returns bins n=2…18 plus explicit histogram,
arithmetic, and cap-resolution flags. Signed weights and subnormalized native
histograms are retained; these are not automatically event probabilities. The
native ordinary factory leaves its NeuGEN multiplicity-cap member uninitialized.
Consequently the ordinary-factory claim is restricted to maximum multiplicity
at most ten, where both possible caps agree. Explicit cap10/cap18 select a
mathematical branch and do not establish native factory initialization.
Native exp/pow/Gamma overflow or underflow domains are unqualified. The stable
internal expression is not used to claim a repaired native model there.

The direct histogram evidence passes 396 native fixtures and all37 XML
coordinates at two FD steps, with maximum scaled discrepancy 4.23e-7. Another
396 exact/adjacent-floating-point threshold fixtures agree with native, eager,
and JIT evaluation. Finite-W projections over [1.1,2.25] cover12 canonical
probe/sign/species/current profiles and all17 bins. Orders16/32 agree in value
and all37 gradients; all74 native FD checks pass. Histogram weights integrated
in W have units GeV and are not cross sections.

Independent review found that an empty W interval could mask a nonfinite model
input. The repaired integral validates finite parameters and constants before
accepting a zero. All12 accepted vectors and all37 gradients remain bit-identical
to the exact archived source. Two regression tests cover all37 NaN/±infinity
controls, invalid constants, and valid zero/zero-gradient behavior. Active
zero-sum histogram renormalization now reports an undefined derivative, including
signed cancellation. A source bridge verifies unchanged raw numerical functions,
24 bit-identical histograms and three full37-coordinate Jacobians;17 focused tests
pass. True multiplicity/Wcut endpoint ties also require explicit
derivative treatment; raw finite-W arrays provide no global certificate.

The uncached KNO composition keeps two invariant masses distinct. The outer
join reconstructs W using the struck species' PDG mass; the AGKY child uses
stored W from the supplied hit four-vector. The top-level and child Wcut can
therefore affect different surfaces. The initial composition pilot passes576
native densities/factors across currents, signs, flavors, species, off-shell
masses and explicit direct/fresh-total flags. Its66-coordinate XML campaign now passes96 fixtures and all132 two-step
checks, with maximum scaled discrepancy4.37e-8. The final source/status bridges and24 isolated KNO eager/JIT/JVP/VJP cases
are included in the bounded package seal.

`kno_cached` rebuilds the native spline inside differentiation. It retains any
leading nodes before the first positive histogram sum and then the restarted
300-node grid, with up to599 active nodes. Padded linear-system rows do not
change active knots. Native negative spline values are retained. Native
zero-neighbor interpolation is asymmetric, and exact interior knots select the
left interval. Independent ROOT probes found and verified the correction of
that interval choice. Four cache profiles, including delayed restart and signed
weights, pass480 reused native points; the replay made no new native calls.
The39-coordinate XML campaign passes all78 derivative checks, with maximum scaled
discrepancy1.028e-5. It reuses157 verified native configurations without new calls.
The top-Wcut stencil uses two smaller steps after a preserved coarse failure;
the independent four-step diagnostic demonstrates second-order convergence with
the original acceptance gate unchanged. Cache restart and sample-branch
topology are discrete derivative boundaries, rather than silently frozen knobs.

The compact cached/uncached native oracle has a bitwise1056-point bridge to the
detailed adapters. The first uncached finite Q²/W bin also passes: C12/proton
EM at E=10, Q²=[0.15,0.75], W=[1.15,1.95], with independent top/child cuts1.75/1.65,
NRB0.8, and structure/PDF floors0.91/0.86. Its value is
0.0030965593741741305 GeV^-2. Orders8/12 differ by2.30e-7 relatively in value
and2.80e-5 in the largest scaled gradient. Nine selected native XML coordinates
pass two FD steps with maximum scaled discrepancy1.62e-8. These historical numerical gates
are not rigorous error bounds; their current-geometry bridge now verifies bit-identical values and all66 gradients at orders8/12. Independent cut partials at coincident physical
discontinuities are not covered; a shared XML alias is a distinct path.

The narrow cached cross-section integral is now separately sealed for the same
C12/proton EM E=10 profile, Q²=[0.15,0.75], W=[1.4,1.405], independent
cuts1.75/1.65 and structure/PDF floors0.91/0.86. Its value is
1.4257137948390984e-5 GeV^-2 per nucleus. Orders4/8 differ by2.14e-15 in value
and1.06e-12 in the largest scaled gradient. All66 XML coordinates pass two native
finite-difference steps, with maximum scaled discrepancy4.37e-8. Its isolated
eager/JIT/JVP/VJP case reproduces the exact qualified rule and all66 gradients
without native runtime access. The uncached12-order integral likewise passes
its separate isolated execution check; its all66 native integral extension is
now independently reviewed and sealed. All132 finite differences pass, with
maximum scaled discrepancy4.37e-8.

The first cached rules failed refinement and remain preserved. The accepted
rule splits live cache-W panels and their frozen-effective-PDF-Q triangle
intersections. The raw lookup must stay constant or remain within one constant
native clamp branch; equal transformed endpoints across the native0.8 jump do
not establish this. Independent review and eight tests close that eligibility
repair, and the accepted nominal value/all66 gradients remain bit-identical.
Two further tests ensure invalid top cuts or an undefined cache cannot become
physical zeros through an empty bin.

The [cached integral seal](../../audit/full-port-execution-2026-10-31/dis-general/kno-cached-integral-seal.json)
verifies267 native request/output receipts and1,986,193 native rows,266 scalar
checkpoints, runtime/configuration identities, source/status bridges and isolated
execution. Its large native caches remain local and ignored by Git; the seal
records their hashes. Broader bins, nonconstant effective PDF-Q, full KNO totals,
tune/nuclear composition remain open.
Independent coincident discontinuity partials are not certified by this result.

The [bounded package seal](../../audit/full-port-execution-2026-10-31/dis-general/agky-kno-seal.json)
verifies733 native request/output receipts and679,298 native rows, source/runtime
identities, the two status-only source bridges,14 AGKY and24 KNO isolated cases.
That earlier histogram/point seal does not include cross-section integral evidence;
the newer cached integral seal above has its own narrow scope. Neither closes a tune.

The [uncached integral seal](../../audit/full-port-execution-2026-10-31/dis-general/kno-uncached-integral-seal.json)
now verifies268 native vectors/3,138,885 rows and267 scalar checkpoints for the
W=[1.15,1.95] profile above. All66 current-source derivatives retain the8/12
refinement check and pass two native steps. The independent
[result review](../../audit/full-port-execution-2026-10-31/review-kno-uncached-result/REPORT.md)
confirms exact parameter paths, steps, inactive controls, source closure and the
separate66-coordinate isolated fixture. Saved native caches were reused only
with matching identities; finite-difference pure scalars were recomputed. The
large raw artifacts remain local with their hashes and resume recipe tracked.
This finite-bin result does not qualify a full KNO total or nuclear/tune sum.
