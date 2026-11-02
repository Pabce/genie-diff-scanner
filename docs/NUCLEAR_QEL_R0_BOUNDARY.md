# Bounded nuclear QE radial-cutoff derivative

The separate **R0=.7 fm** active-cutoff fixture passes independent review of
the full live radial-rule derivative against a source-derived native boundary
reference. The [acceptance receipt](../audit/continuous-campaign-2026-11-02/radial-r0-review/acceptance.json)
records the scope and hashes. The nominal R0=1.4 fm fixture is unchanged.

This is C12, positive muon neutrino, E=.8 GeV, LocalFGM, density vertex method,
UseNuclearModel binding, pmax=1.0005 GeV, cutoff=.70037 GeV, SRC fraction=.2,
removal energy=.0317 GeV, momentum-dependent and force-positive removal enabled.
The pinned native commit is `b230cbdd6b35bedcd0725cd0962a9ff57d58d695`.

## Source identity and independent reconstruction

For this fixture R0 enters only the density-vertex cutoff
`L = 3 R0 A^(1/3)`. It does not enter fixed-radius conditional physics,
Pauli support or the C12 MHO density. With
`Z = integral_0^L r^2 rho(r) dr`, the exact continuous derivative is
`I' = L' L^2 rho(L) / Z * (sigma(L) - I)`.
The analytic measure reconstruction retains the native rounded density
normalization and agrees at the active cutoff to floating-point precision.

The pure finite-rule derivative independently includes every weight derivative
and moving-radius derivative. It reuses 1,392 exact r4/p64 and 2,784 exact r8/p64
conditional values; only four/eight new truncated-shell radii are evaluated.
At r8/p64/c16/q32/phi24 the value is `1.1938471145788238e-10 GeV^-2` per nucleus
and the R0 derivative is `1.5252304018433063e-12 GeV^-2` per nucleus per fm.
This agrees with the continuous pure boundary reference to 7.02e-15 relative.

The native r4/p32/c16/q32/phi24 expectation is reconstructed over all 1,396
radii: 1,365 exact cached native inputs and 31 fresh inputs. The fresh inputs
include four new shell radii and 27 interior radii whose independently exported
bisection coordinates changed at floating-point precision. No near-equal
radius was treated as an exact cache hit. The native value is
`1.1938470798580024e-10 GeV^-2` per nucleus, differing from the matched pure
value by 1.46e-10 relative. Separate pure p32-to-p64 refinement changes the
result by 2.96e-8.

One fresh p64 native endpoint at the exact exported cutoff
`4.807799818723993 fm` gives `1.3739130178826825e-10 GeV^-2` per nucleus.
Together with the native expectation it gives the continuous boundary reference
`1.5252306969628232e-12 GeV^-2` per nucleus per fm. Pure r8 AD differs by
1.94e-7 relative, or 1.73e-9 after scaling by R0/value. Independent summation
of native momentum partials reproduces this result to rounding precision.
The previous endpoint one ulp away and all earlier manifests are preserved.

This is a source-derived continuous reference composed from native evaluations.
It is not a finite difference of the owning native `Integral`. The native
reference combines a p32 radial expectation and a p64 endpoint; the explicit
momentum refinement is part of the evidence.

## Limits retained

At nominal R0=1.4, the cutoff lies in a tiny density tail. Radial order 4 gives
the wrong derivative sign despite an accurate value; order 8 still differs
from the pure boundary identity by 9.40e-5 relative. A value-scaled criterion
alone would conceal this weakness. The nominal relative tail derivative stays
unqualified.

Generic nuclear-gradient statuses, other nuclear XML coordinates, integrated
form-factor gradients, joint convergence of all five axes, owning Integral
and full tune qualification remain unchanged. The angular-value continuation
is separate. Refinements are diagnostics rather than rigorous uncertainty bounds.

The [artifact reuse receipt](../audit/continuous-campaign-2026-11-02/radial-r0-review/artifact-reuse.json)
points to the existing lossless native archive. Its
[restore helper](../audit/continuous-campaign-2026-11-02/radial-review/restore.py)
restores missing originals with `--restore` and refuses divergent files.
The independent measure, chain-rule and native readbacks launch no scientific
workers. No costly native calculation was repeated for this review.

The [nominal R0 continuous-boundary reference](NUCLEAR_QEL_R0_NOMINAL_REFERENCE.md) is independently accepted at 1.85e-7 relative to the native-derived composition. The literal finite-rule r4/r8 AD limitations remain, both one-ulp geometry conventions are explicit, and no production derivative or full-tune qualification changed.
