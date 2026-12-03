# Fixed nuclear-state angular integration

This qualified fixed-state slice integrates the fixed-state LS CC COM measure over its
native angular support. It does not yet average the initial nuclear radius,
momentum or removal energy, and does not close a tune or the empirical-MEC QE
normalization dependency. The implementation is
`nuclear_qel_angular_integral`; the underlying coordinate contract is described
in [the beam-COM port](NUCLEAR_QEL_ANGLES_PORT.md).

The [qualified campaign](../../audit/full-port-execution-2026-10-31/nuclear-qel-angles/integrals-qualified-v2/summary.json)
compares 14 fixed-state angular totals: C12 muon neutrino/antineutrino in all
four binding modes, C12 electron/tau neutrino and antineutrino in
UseNuclearModel, and Ar40 muon neutrino/antineutrino in UseNuclearModel.
Native adaptive linear-Q²/azimuth integration and standalone split log-Q²
quadrature agree to 1.88e-14 relative. Native relative tolerances 1e-8 and
1e-10 and standalone orders 32 and 64 were checked independently; the largest
standalone refinement change is 1.29e-12 relative. No native GSL failure was
accepted.

All 42 continuous FF/rate XML controls have two-step native finite-difference
checks over three C12 states (muon neutrino, muon antineutrino, tau neutrino),
with maximum scaled discrepancy 7.90e-9. Initial momentum components, removal
energy, beam energy and nuclear radius also have two-step native checks: 36
comparisons, maximum scaled discrepancy 2.51e-9. Radius derivatives propagate
the separately exported native local-FGM and Pauli hbar-c constants through
their corresponding Fermi momenta. Fine/coarse derivative differences are at
most 1.71e-14 in the campaign's nominal-value scaling. These checks qualify
the recorded configurations and their tested smooth neighborhoods; they do
not establish arbitrary-target or boundary-derivative coverage.

The earlier 16→32 campaign failed its unchanged 3e-7 refinement gate for an
OnShell state (2.42e-6 change), even though the fine value already matched the
native reference. Its [failure receipt](../../audit/full-port-execution-2026-10-31/nuclear-qel-angles/integrals-qualified-v1/value-failure.json)
is preserved. The accepted campaign increased the rule orders rather than
relaxing the gate. The [seal](../../audit/full-port-execution-2026-10-31/nuclear-qel-angles/integrals-qualified-v2/seal.json)
binds implementation, validation, native runtime and test evidence.

## Moving support

At fixed state the lab lepton energy is `A0+A1 Q²+B(Q²) cosφ`, where B² is a
quadratic polynomial in Q². Each native q0-tilde, Pauli and Q²-tilde condition
can therefore be written

```
C0 + C1 Q² + D B(Q²) cosφ > 0
```

with the inclusive Pauli endpoint differing only on a measure-zero boundary.
An azimuth interval opens or closes when `(C0+C1 Q²)²-D² B(Q²)²=0`. Switching
between two active bounds occurs at the affine equation
`Ci(Q²) Dj-Cj(Q²) Di=0`. The outer integration splits at every real root inside
the native Q² interval. It also retains the native massive-lepton endpoints.
All coefficients, roots, sorted/clipped boundaries and normalization factors
remain live under AD. No response smoothing or frozen support is introduced.

The stable polynomial solver handles the linear limit. Its JVP follows the
implicit equation:

```
dQ² = -[(Q²)² da + Q² db + dc] / (2 a Q²+b)
```

This retains the derivative with respect to the quadratic coefficient even
when that coefficient is exactly zero. Double roots within live support and
coincident active constraints have unqualified two-sided derivatives. The
collinear beam/boost coordinate degeneracy is also explicit.

Within each Q² panel the default rule maps a Gauss coordinate through sin² to
log Q². The azimuth interval uses another sin² change of variables. These
maps regularize endpoint algebraic behavior while preserving the exact
measure and sharp support. A separate linear-Q² option is available; log-Q²
requires a strictly positive lower bound and otherwise returns unsupported.
The output is GeV⁻² per nucleus at the specified initial state; the species
count is already included. There is no threshold-acceptance division.

## Numerical and reference contracts

`integral` is a raw fixed-rule evaluation. Its error is NaN and its status
checks input/physics domains; numerical acceptance requires refinement.
`checked_integral` compares orders (n,m) and (2n,2m), reports their difference,
and returns NONCONVERGED when the requested value tolerance is not met. This
is an estimator, not a rigorous error bound. A successful value check leaves
numerical gradient convergence UNQUALIFIED; derivative refinement is separate.
Invalid states remain invalid even if an angular interval is empty.
An exactly zero value (for example, zero CC rate scale) also leaves gradient
convergence unqualified: its scale derivative can be nonzero. A coordinate
degeneracy retains the stronger UNDEFINED_DERIVATIVE status. The
[wrapper-only correction](../../audit/full-port-execution-2026-10-31/nuclear-qel-angles/integrals-checked-status-v1/seal.json)
preserves the raw-integral implementation used by the native campaign.

The independent native adapter calls the unchanged linked
`ComputeFullQELPXSec`, with ROOT boosts and rotations. It solves the support
boundaries in ordinary C++ and integrates each panel using adaptive GSL on
linear Q² and ordinary azimuth. It exports tolerance, outer error estimate,
maximum inner estimate, failures, function-call count and panel count. Source,
headers, executable, loaded images, XML and PDG identities are recorded. No
native sampler or mutable GENIE source is involved.

This native projection tests the mathematical angular measure used by
NewQEL. It is not a claim that an unsplit native integrator with a loose
absolute tolerance returns the same numerical answer. The nuclear-state
average remains a separate required integration. In that average,
below-threshold states contribute zero; they must not be removed and the
remaining distribution renormalized. The event generator's state-dependent
angular proposal is a separate law and is not used here.
