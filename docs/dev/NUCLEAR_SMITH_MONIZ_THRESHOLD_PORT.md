# Regular Smith–Moniz equation threshold

`nuclear_smith_moniz_threshold.threshold` solves the regular nuclear
overlap equations behind the pinned native `SmithMonizUtils::E_nu_thr_SM`.
It is a geometry service. It does not implement the finite-tolerance native
minimizer's numerical threshold, its nonbracketing fallback, a cross-section
integral, or a complete tune.

The inputs are the physical initial/final/lepton masses, nuclear target and
residual masses, kF and removal energy. They remain live in the energy root,
its center-of-mass Q² interval, and the inner minimum. For
`U=sqrt(mi²+kF²)-Er`, `b=U²-kF²` and `W=Mr+mf`, the explicit profile requires
positive finite masses and kF with U>0, b>0 and Mt>U. The resolved removal
energy can be signed, and the remnant plus recoil can be lighter than the
target. For a positive starting energy the lower CM endpoint must lie above
the lepton pole and the nearer bound-state square-root boundary. When an
upward correction is needed, the gap must change sign before 50 GeV. For
a negative starting energy the service returns zero if both CM endpoints
lie below the lepton pole, above the square-root boundary, and have negative
gaps. Other unsupported inputs carry a separate validity flag and NaN.

The nuclear-opening threshold is `((W+ml)²-Mt²)/(2Mt)`; the bound-nucleon
threshold is `((mf+ml)²-b)/(2(U+kF))`. Their respective contact Q² values are
tested against the other constraint. Where neither analytic threshold opens
the common support, the implementation solves for zero of the minimum of the
native Fermi-lower minus lepton-upper transfer gap over the live CM interval.
The gap is strictly convex in Q² on the declared regular profile. The minimum
uses its endpoint when the derivative has the corresponding sign, otherwise a
bracketed stationary point. The correction root is bracketed below 50 GeV.

The custom derivative is the implicit root derivative. Its inner envelope
derivative retains the moving CM endpoint contribution when an endpoint is
active; an interior stationary minimum has zero Q²-envelope contribution.
Nothing freezes a physical boundary or differentiates through a search loop.
Exact competing-constraint/minimum-branch ties are outside ordinary derivative
qualification. The raw result provides validity, branch and tie information;
numerical acceptance belongs to the bounded evidence profile.

The native reference independently minimizes the *linked native gap* with a
derivative-free golden search, explicitly compares both endpoints, and brackets
the outer root. It records 80/120-iteration results and the unchanged native
public threshold side by side. At exact CM collapse the equation profile uses
zero momentum; the native minimizer's epsilon prescription remains separately
documented. Native source, ABI and global PDG state are unchanged. Development
hooks override cached scalar inputs only inside the isolated observer process,
including every corresponding squared-mass cache. XML/table overrides export
the actually selected values and reject unknown table fallback.

The accepted value pilot covers 72 values: He4/C12/Pb208, all six lepton
sign/flavor choices, and both native Fermi tables with parametrization on/off.
The maximum equation-threshold absolute/scaled discrepancy is 8.05e-15;
80→120 refinement is 1.62e-16. The default public native threshold differs by
up to 4.15e-8 GeV (relative 3.70e-7) because of its finite minimization tolerance;
that numerical profile is not promoted as equivalent.

The accepted derivative profile in
`audit/full-port-execution-2026-10-31/nuclear-smith-moniz-threshold/xml-v6`
covers all seven scalar inputs and six selected XML controls: proton/neutron
Fermi table cells and removal offsets for C12 and Pb208. Eight states cover
all six C12 sign/flavor choices and both Pb208 muon branches. All 26 two-step
checks pass the unchanged 3e-7 scaled gate; the maximum is 2.537e-7.
The independently refined native 80/120 derivatives are identical at these
recorded stencils.

Earlier failed stencils and classification diagnostics remain separate. A
60-digit Decimal calculation reproduces the two-point target-mass curvature
failure. Five-point mass stencils remove that truncation. The original outer
five-point node crossed a C12 antineutrino threshold branch and was rejected.
Accepted target-mass fractions are 6e-8 and 3e-8; residual-mass fractions are
8e-8 and 6e-8. The smaller residual-mass step previously failed because native
root rounding dominated the difference. Every accepted outer and inner native
stencil point must retain the physical threshold branch. No failed result is
overwritten or relabeled as accepted, and no model or native observer equation
changed during these diagnostics.

The initial isolated proof exposed a pinned-JAX batched reverse-mode transpose
failure in nested custom-JVP control flow. The archived source and failure are
retained. The repair writes the same envelope partials as an explicit linear
tangent expression; all forward root equations are AST-identical. The 72 native
value cases remain bitwise identical, and the largest forward-AD change is
4.45e-16 with a unit scale floor. All 64 native payloads were reused with verified
identities. Five focused tests and the fresh isolated eager/JIT/JVP/batched-VJP
proof pass for the eight saved states and all seven scalar derivatives, with
native libraries and reference paths unavailable. The exact bridge is
`nuclear-smith-moniz-threshold/batched-reverse-repair-v1/result.json`.
The exact source/runtime/configuration and accepted evidence identities are
recorded by `nuclear-smith-moniz-threshold/seal.json`. Source-only reviews are
`review-nuclear-smith-moniz-threshold/{result.json,observer-result.json}`.
The regular Q² bounds and transfer geometry have their own independent sealed
contracts; none of these pieces alone establishes a full Smith–Moniz total.

The [branch index](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-threshold-branches.json)
reuses the 72 linked receipts. It identifies 28 nuclear openings, 41 bound
nucleon openings, and three corrected roots at the upper CM endpoint. In 17
bound-analytic cases the finite-precision native minimizer reports a correction
smaller than 1e-15 GeV. The index preserves each reported value and receipt
identity. The [signed-removal evidence](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-exothermic-gradient-v1/summary.json)
checks additional configurations on the extended regular and zero-opening domains.

For a nonnegative bound-nucleon tangent Q², a strictly convex physical gap
cannot acquire a corrected root at an interior minimum. At the bound-nucleon
threshold its gap vanishes at that tangent. Its energy derivative at fixed
nonnegative Q² is strictly negative, so above the bound threshold the same
tangent gives a negative gap. Any interior stationary point minimizes the
strictly convex gap over the common smooth domain and has gap at most that
negative value. Corrected roots in this domain therefore come from a moving
CM endpoint. This argument assumes the nonnegative tangent and the absence
of a pole or radicand boundary between it and the interval.

The lower CM endpoint has a linked He4 ντ witness with the configured
neutron Fermi momentum 0.4 GeV and removal energy 0.02 GeV. The corrected
opening is 2.3333900702467556 GeV and the lower-endpoint slope is positive.
The exact portable root agrees with the independently solved native
endpoint within 4.45e−16 GeV scaled by energy. The native default threshold
utility reports 2.333390082515598 GeV under its finite numerical tolerance.
Both exact-source XML columns pass two native steps, with worst scaled
error 2.65e−10, and the portable VJP and JVP agree.
[Lower-endpoint receipt](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-lower-threshold-v1/summary.json)

When the two analytic starting energies coincide, a strictly higher corrected opening follows the overlap equation. A He4 ντ case gives both starting energies as 2.2289060177 GeV and the physical root as 2.2681542098 GeV. Across the central point and eight Fermi-momentum and removal-energy shifts, the native minimizer stays within 1.76×10⁻¹⁴ GeV² of the lower CM endpoint. Its gap slope exceeds 0.0847 throughout. The checked derivatives are −1.069721706 in kF and +0.992045738 in removal energy. [Native threshold and derivative comparison](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/corrected-threshold-inactive-seed-v1/summary.json)

### Resolving physical masses from the GENIE particle table

A resolved Smith–Moniz manifest can supply `assets.pdg_table` with the ROOT
PDG table's `path` and `sha256`. Pass its base directory as `asset_root` to
`compile_model` for relative paths. Use an empty `medium` for a heavy target
or an empty `masses` for a light target. Any masses supplied alongside the
asset must agree with the table. The compiler looks up the signed outgoing
lepton, the struck nucleon and the recoil nucleon. For A ≥ 4 it also requires
both the target and residual isotope, as GENIE does at interaction setup.

The stock table gives 3,347 heavy isotopes and 6,694 target/hit combinations.
The residual plus final nucleon is heavier than the target for 6,297
combinations and lighter for 107, before including the charged lepton. The
290 missing residuals have no native mass. Direct setup exits for both the
Be5 neutron and H4 proton examples. [Linked mass census](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-runtime-isotope-masses-v1/summary.json)

### All stock heavy-target openings

The [stock opening census](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-stock-openings/complete-review.json) covers
57,669 signed electron, muon and tau rows. Both table names enter independently
where GENIE reads them. Above A=5 the parametrized branch is table independent.
All 5,063 differences beyond the comparison tolerance were positive shifts in
GENIE's reported threshold. The linked gap changed sign across the portable
opening in every case. The largest difference was 2.265423 keV for Rg280
νe. Three [literal owning calls](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/smith-moniz-stock-opening-band/summary.json)
at energies inside these narrow intervals returned zero. This completes the
stock threshold census within requirement 7.1.
