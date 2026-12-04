# Stationary nuclear MAID regular fresh P33 total

The selected `DirectAS-RSOriginal` profile is qualified for an Ar40 proton
with an electron and an Fe56 neutron with a positron, at E=4 GeV, for
`P33(1232)`. The pure JAX
[`maid_nuclear_integrals.regular_total`](../../src/genie_diff_scanner/models/maid_nuclear_integrals.py)
integrates the owning density in dW dQ² and returns GeV⁻² per nucleus. The
stationary physical hit and one static Z/N species factor are explicit.

This is a fresh owning-density integral with MAIDW2, PionOnly width and the
RSLab RS provider. It inherits the elementary
[regular-domain certificate](MAID_RS_REGULAR_TOTAL_PORT.md), including the
physical pion threshold/pseudothreshold, massive support and live Wcut/Q²
boundaries. Outside that sufficient domain the result stays unqualified.
Raw gradients are unqualified and numerical errors are NaN. No nuclear
momentum average, binding correction or Pauli factor is supplied.

The [immutable seal](../../audit/full-port-execution-2026-10-31/maid/nuclear-integral-seal-v1/seal.json)
binds 92 native vectors / 172 integral rows, active XML membership and
precedence, source/binary/runtime identities and all saved checks:

- All 20 selected-consumer XML coordinates at two fresh native steps: 40
  comparisons, maximum scaled discrepancy 3.603×10⁻⁸ at the unchanged 2×10⁻⁵
  gate. The other 72 resonance coordinates are source-inactive for P33.
- Pure rules (20,32) → (32,48): value refinement 2.000×10⁻⁹ and all-20
  gradient refinement 1.496×10⁻⁷.
- Four independent native adaptive comparisons, two tolerances per target:
  maximum discrepancy 1.011×10⁻⁸. Every status, error budget and evaluation
  cap passes. Each native ordinate also checks the exact species factor
  against an owning assume-free call at the same state.
- Two isolated native-free value/JIT/JVP/VJP proofs with complete
  20-coordinate operator arrays; two composition tests and the four
  unchanged elementary regular-domain tests.

The [independent source review](../../audit/full-port-execution-2026-10-31/review-maid-nuclear-integrals/source.json)
checks the measure, once-only species factor, native physical-hit support,
child status propagation and exact observer derivation. The adaptive rule
and fixed Gaussian XML checks are distinct numerical evidence; neither
qualifies literal cached `MAIDRESXSecFast::Integral` or its numerical defaults.

This result does not qualify other targets, energies, flavors, providers,
resonances, resonance sums, moving-target folds, outgoing bins, arbitrary
support coincidences or physical-mass derivatives. The established C12
implementation is unchanged.

[Independent saved-result review verifies all 92 vectors, 40 stencils, both refinements, four adaptive comparisons and both complete raw operators.](../../audit/full-port-execution-2026-10-31/review-maid-nuclear-integrals/results-v1/result.json)

The [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-nuclear-integrals/results-v1/result.json)
verifies the sealed native identities, reconstructed derivative comparisons
and complete isolated operator arrays without new scientific runs.
