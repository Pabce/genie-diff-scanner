# Developing stationary Nieves angular integral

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

The independent [source theorem](../audit/full-port-execution-2026-10-31/nuclear-nieves-stationary/source-v1/CONTRACT.md)
and its [review](../audit/full-port-execution-2026-10-31/review-nieves-stationary-support/result.json)
do not establish numerical acceptance. Seven structural tests pass in 5.10
seconds, checking the algebraic residual identity, monotonicity, both implicit
roots and derivatives, COM support masks, the constant-integrand angular
measure, malformed/empty distinctions and child status propagation. Native
azimuth invariance, independently integrated angular values, moving-boundary
and XML derivatives, and quadrature refinement still require evidence. Raw
errors are NaN and successful raw gradients remain unqualified.

The ordered Lindhard inputs are explicit and separate from the binding and
Pauli services. The native antineutrino swap is retained. The kernel does not
replace a selected table with a density-derived approximation. The existing
qualified point/provider modules remain unchanged.
