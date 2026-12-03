# QE tensor total-domain projections

`qel_tensor_totals` projects the named SuSAv2 or microscopic/hybrid owning
density over the literal `MECXSec` outgoing-lepton rectangle. Its raw API keeps
derivatives unqualified. Two recorded SuSAv2 config1 profiles and two microscopic/hybrid profiles now have native XML derivative qualification. No stochastic native-total or tune equivalence is claimed.

`NSV-Q3Max` is a live XML coordinate. For E below it, native integration spans
Tl from zero to E−ml and cosine from −1 to 1. For E greater than or equal to
it, the outgoing total energy starts at `sqrt(ml²+(E−Q3Max)²)` and cosine
starts at `sqrt(1−(Q3Max/E)²)`. This rectangle permits transfers above Q3Max;
it must not be replaced with a sharp transfer veto. The equality branch changes
the cosine domain and has no general derivative qualification.

The stationary QE threshold uses the native hit/recoil masses separately:
`max(0, ((recoil_mass+ml)²−hit_mass²)/(2 hit_mass))`. Native omits the incoming
mass-squared subtraction even in its EM threshold. Tensor contraction still
uses the actual incoming momentum, while native guard geometry and its
q3/(E kf) Jacobian use E. All live point controls, shifts, normalization factors,
physical/table panels and the rectangle remain in the pure graph.

Three analytic tests pass: the exact rectangle branch and threshold, a constant
Tl/cos density with a live Q²-cut sliver and moving Q3Max, and malformed/missing
inputs before threshold-zero handling. The first derivative test exposed an
inactive massless root's sqrt(0) tangent. Its [preserved repair](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/inactive-root-repair-v1/resolution.json)
preserves positive-root arithmetic and makes zero-radicand candidates exact
zero with safe inactive evaluation; the original failure
remains available. These tests establish algebra and measure only.

The separate `qel_susav2_total_domain` observer calls the actual native density
and exports the resolved integrator registry, threshold, masses and rectangle.
It uses deterministic cell-split nested adaptive integration with a global
call cap and an estimated-error budget. Original `MECXSec` VEGAS/MISER settings,
unused `split-integral`, cached totals and event sampling are separate contracts.
All returned raw derivatives are unqualified and numerical errors are NaN.

The [config1 pilot](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/pilot-xml-v1/summary.json)
uses Ar40 at E=.3 GeV, NSV-Q3Max=.2 GeV and an explicit target Q-value shift
of −.03. Its neutrino-neutron and electron-proton projections agree with the
independent native adaptive density integral within 3.56e-13. Gauss4→8
value and all-eight-coordinate gradient refinement are at most 2.03e-13.
Two [isolated executions](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/standalone-v1/summary.json)
verify native-free JIT/JVP/VJP with the original tensor input. The [config1 seal](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/seal-v1/seal.json) verifies all 16 selected XML-coordinate occurrences at two native steps (32 checks), including the moving NSV-Q3Max and applied EM Q² cut. Maximum scaled FD discrepancy is 5.285e-6 at the unchanged 3e-5 gate. It checks 68 native vectors, 102 loaded images and 812 file identities. An independent [saved-result review](../../audit/full-port-execution-2026-10-31/review-qel-tensor-totals/results-v1/result.json) recomputes all 32 FD checks and both isolated derivative proofs with no finding. The EM cut uses the
explicit optional Kinematics registry, as in the qualified config1 point/bin
profile; it is not a nominal tune XML read.

The [microscopic pilot](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/microscopic-pilot-v2/summary.json)
contains CRPA Ca40 νμ at E=.3, NSV-Q3Max=.2 and HF-hybrid Ar40 anti-νμ at
E=.3, NSV-Q3Max=.1. Both use their explicitly recorded optional shifts.
Native adaptive tolerances 1e-7 and 1e-9 return identical values, agreeing
with the pure refined rules within 6.10e-16; all selected XML gradient
refinement is at most 1.65e-12. These are separate bounded profiles. The
original HF-hybrid NSV-Q3Max=.2 pilot exhausted its five-million density-call
cap and remains unqualified; the [continuation record](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/microscopic-cap-continuation-v1/profile.json)
retains that failure and proves unchanged CRPA pure rules were reused exactly.

A [separate observer bridge](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/integrator-identity-guard-v1/result.json)
adds an unconditional actual `genie::MECXSec/Default` child-identity assertion
and exports that identity. Both CRPA tolerances and both config1 cases retain
exact values and row metadata. Original observer sources and binaries remain
available. The bridge changes provenance checks only; numerical acceptance
still requires finite errors, successful status, cap headroom and refinement.

The two [microscopic isolated proofs](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/microscopic-standalone-v1/summary.json)
now pass full JIT/JVP/VJP against the refined saved profiles with only declared
original tensor inputs. The [microscopic seal](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/seal-v1/microscopic-seal.json) verifies all 15 selected XML-coordinate occurrences at two native steps (30 checks), including moving NSV-Q3Max and the optional selected shifts. Maximum scaled FD discrepancy is 7.914e-6 at the unchanged 3e-5 gate. It verifies 64 native vectors, 102 loaded images and 842 file identities. These qualifications apply only to the two recorded profiles; the broader HF rectangle remains unqualified.

The microscopic [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-qel-tensor-totals/microscopic-results-v1/result.json) independently recomputes all 30 FD checks and verifies both isolated proofs, native error/status/cap checks and rectangle readbacks, with no finding. Its [closure anchor](../../audit/full-port-execution-2026-10-31/qel-tensor-totals/seal-v1/microscopic-review-closure.json) preserves the original seal bytes.
