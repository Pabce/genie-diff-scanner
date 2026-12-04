# Stationary nuclear MAID outgoing point density

[`maid_nuclear_projection.outgoing_density`](../../src/genie_diff_scanner/models/maid_nuclear_projection.py)
applies the native hit-species count once to the stationary physical-mass
outgoing density. The measure is d²σ/(dE′ dcosθ), GeV⁻³ per nucleus; divide by
2π for a density per steradian. This profile has no Pauli effect, nuclear
momentum or binding average, or RS fallback. The physical coordinate map and
its determinant `2 M p_in p_out / W` remain independent of fitted resonance
and helicity-provider masses.

The [bounded seal](../../audit/full-port-execution-2026-10-31/maid/nuclear-projection-seal-v1/seal.json)
checks 3,000 actual native outgoing point values across C12, Ar40 and Fe56,
both hit species, and the explicit `Default`, `DirectAS-RSOriginal`,
`DirectAS-RSOriginalP33`, `RSOriginalP33` and `RSOriginalP33-QStar` profiles.
Each profile includes all six charged-lepton signs/flavors at 10 GeV for four
representative resonances, plus 56 matched E=4 GeV electron states per target.
The native normal-target and same-state assume-free values verify the count.
Maximum outgoing-value disagreement is `6.905e-13` relative; the native
Jacobian agrees within `1.410e-14`.

Only `DirectAS-RSOriginal` has XML derivative closure in this seal. Its 92
coordinates at the 168 matched E=4 states use two immutable prerequisites:
the [stationary nuclear point seal](../../audit/full-port-execution-2026-10-31/maid/nuclear-rs-seal-v1/seal.json)
and the [free outgoing projection seal](../../audit/full-port-execution-2026-10-31/maid/rs-projection-seal-v1/seal.json).
The exact static count and XML-independent physical-mass Jacobian transport
all 184 inherited native stencil comparisons and ten additional selected
nuclear comparisons. The maximum scaled discrepancy is `1.634e-5`, below
the unchanged `2e-5` gate. This transport retains the prerequisites' regular
support and provider branches; it does not differentiate new moving geometry.

Two isolated proofs exercise the actual nuclear outgoing entry point for
Ar40 protons and Fe56 neutrons. Each checks all 92 live coordinates through
JIT, JVP and every VJP component against the transported full Jacobian, with
no native libraries, processes or repository reads. Two focused analytic
tests check composition and unsuccessful-child propagation. The
[independent source review](../../audit/full-port-execution-2026-10-31/review-maid-nuclear-projection/source.json)
checks the once-only count, masses, native observer derivations and status
propagation. The final sealer binds every new fixture to exact native
request/output bytes and both prior immutable seals. The
[independent saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-nuclear-projection/results-v1/result.json)
rechecks all inherited and fresh stencils, the exact transported Jacobian and
both raw operator arrays without new scientific runs.

The separate [ordinary Default seal](../../audit/full-port-execution-2026-10-31/maid/nuclear-default-projection-seal-v1/seal.json)
adds all 380 regular XML coordinates at the same 168 matched E=4 GeV
stationary nuclear states. It binds the immutable
[Default nuclear density seal](../../audit/full-port-execution-2026-10-31/maid/nuclear-default-seal-v1/seal.json)
and [Default free outgoing seal](../../audit/full-port-execution-2026-10-31/maid/default-projection-seal-v1/seal.json),
reconstructing all 760 inherited and ten fresh selected nuclear stencil
comparisons through the exact native Jacobian. Maximum scaled discrepancy is
`1.6361e-5`, below the unchanged `2e-5` gate. Two additional isolated Ar40-proton
and Fe56-neutron proofs exercise the actual nuclear outgoing entry point,
checking all 380 JVP/VJP components against the transported full Jacobian.
The 48 availability coordinates remain excluded. This seal reuses the five
verified native projection vectors and adds no new scientific native calls.

Raw gradients remain unqualified outside these receipts. The other three RS
selectors currently have value evidence only in these projection seals. No arbitrary target, physical-mass or kinematic
derivative, finite bin, total, nuclear fold or tune-dispatch qualification is
implied.

The ordinary Default 380-coordinate outgoing closure has an independent
[saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-nuclear-projection/default-results-v1/result.json),
which verifies the inherited native stencils, projection payloads, full
Jacobian transport and both actual isolated operators without new science runs.
