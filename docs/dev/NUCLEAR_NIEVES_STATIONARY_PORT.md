# Bounded stationary Nieves angular integral

`nuclear_nieves_stationary` is a new raw zero-spatial-momentum reduction of the
ordinary Nieves angular density. It currently excludes RPA, Coulomb, Q-value
shifts, OnShell and the optional averaged debug tensor. It is neither a nuclear
state average nor a native `XSec(kPSQ2fE)` call: GENIE's relevant measure is
`kPSQELEvGen`, projected using the exact COM Jacobian.

The physical recoil transfer `u=E_recoil-mi` makes the momentum and effective
transfer relations affine or quadratic. The native physical-Q², positive-q0,
effective-Q² and optional Pauli cuts become lower bounds. The Lindhard veto
adds at most two lower roots. Both unsquared residuals are strictly decreasing
on the declared domain, including the literal positive `kASmallNum=1e-6`
floor. A bracketed root has an implicit derivative; numerical brackets do not
carry physical derivatives. Exact active-boundary ties remain unqualified.

The independent [source theorem](../../audit/full-port-execution-2026-10-31/nuclear-nieves-stationary/source-v1/CONTRACT.md)
and its [review](../../audit/full-port-execution-2026-10-31/review-nieves-stationary-support/result.json)
do not establish numerical acceptance. Eight structural tests pass in 4.85
seconds, checking the algebraic residual identity, monotonicity, both implicit
roots and derivatives, COM support masks, the constant-integrand angular
measure, malformed/empty distinctions and explicit invalid-child precedence.
Raw errors are NaN and successful raw gradients remain unqualified; the
bounded numerical qualification is recorded separately below.

The ordered Lindhard inputs are explicit and separate from the binding and
Pauli services. The native antineutrino swap is retained. The kernel does not
replace a selected table with a density-derived approximation. The existing
qualified point/provider modules remain unchanged.

The first source/runtime-locked value pilot now covers six C12 E2 GeV
stationary states: both muon signs with BR/Default Lindhard tables and Pauli
off/on, plus explicit SuSA table-cell fixtures exercising the two monotone
Lindhard roots. The zero-kF second-root fixture is a value-boundary case and
does not establish an ordinary kF derivative. RPA, Coulomb, relative Q-value
shift and debug averaging are off; binding is UseNuclearModel with .025 GeV
removal. Actual provider, table, form-factor and ordered kF readbacks are
asserted in every native configuration.

Eight independently integrated native cosine vectors (12 integral rows) use
16 fixed panels, ROOT adaptive quadrature and two relative tolerances. Four
fixed azimuths verify the stationary symmetry. Pure live-support log-Q² rules
32/64 agree with the native values within 9.976e-11 relative; the largest pure
rule change is 1.379e-15 and the native tolerance change is 1.005e-8. The saved
receipts and source/runtime hashes are in `nuclear-nieves-stationary/pilot-v1`.
This qualifies only these recorded values, not the owning stochastic native
Integral or a nuclear-state expectation.

The [bounded seal](../../audit/full-port-execution-2026-10-31/nuclear-nieves-stationary/seal-v1/seal.json)
now closes the two nominal BR/Default, Pauli-off signed-muon states. All 42
form-factor/model controls, both selected Fermi table cells, removal and energy
have direct two-step native integrated finite differences: 92 checks, maximum
scaled discrepancy 2.372e-8 under the unchanged 3e-6 gate. All 46 pure partials
refine from order32 to64 within 4.366e-14; the nominal native values agree
within 7.442e-13. Two isolated production processes check eager/JIT values,
all46 JVPs and every VJP component without native images, modules, subprocesses
or reference-repository access.

The original coarse KF stencil crossed a nearby Lindhard support boundary:
its scaled discrepancy .0869 and native outputs are preserved. Explicit
support classifications show that the replacement fractions 1e-6 and 3e-7
stay within the same open nominal branch, where both selected table-cell
partials are exactly zero in pure and native calculations. The original 42
completed XML checks and both full46 pure rules were reused unchanged. This
is evidence of local inactivity, not a global zero-gradient claim. Removal
and energy use the original two steps. The seal includes 195 native vectors /
386 integral rows, including the failed crossing diagnostic, and 102 runtime
image identities.

The independent conditional source proof remains valid: the 42 form-factor
controls do not move support or quadrature geometry within the finite,
nonsingular accepted neighborhood. Direct integrated FD now checks those
columns as well. Active-root derivative fixtures, other target/energy/flavor
domains, RPA/Coulomb/shift/debug/OnShell, the owning stochastic native Integral
and a nuclear-state expectation remain separate work.

[Independent saved-result review verifies all 195 vectors, 92 stencils, full-gradient refinement and both complete raw operators, retaining the coarse KF crossing failure.](../../audit/full-port-execution-2026-10-31/review-nieves-stationary/results-v1/result.json)
