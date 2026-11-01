# Regular Smith–Moniz equation threshold

`nuclear_smith_moniz_threshold.threshold` solves the regular endothermic
overlap equations behind the pinned native `SmithMonizUtils::E_nu_thr_SM`.
It is a geometry service. It does not implement the finite-tolerance native
minimizer's numerical threshold, its nonbracketing fallback, a cross-section
integral, or a complete tune.

The inputs are the physical initial/final/lepton masses, nuclear target and
residual masses, kF and removal energy. They remain live in the energy root,
its center-of-mass Q² interval, and the inner minimum. For
`U=sqrt(mi²+kF²)-Er`, `b=U²-kF²` and `W=Mr+mf`, the explicit profile requires
positive finite masses and kF, nonnegative removal, U>0, b>0, Mt>U and W>Mt.
The larger of the two analytic lower thresholds must lie between 0 and 50 GeV.
Unsupported or nonbracketing inputs return NaN with a separate validity flag.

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
