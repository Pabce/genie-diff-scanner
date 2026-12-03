# Dark-DIS owning-state value pilot

For GDM18_00a_00_000 at E=20 GeV, the selected Velocity0 C12 proton u-valence
row now has native/pure agreement across the full massive W/Q2 domain.
This is bounded value evidence; quadrature convergence remains open.

| Q2 / x order | Nonzero nodes | Cross section, GeV^-2 per selected C12 row |
| --- | ---: | ---: |
| 2 / 2 | 2684 | 0.0016520955429405566 |
| 4 / 4 | 10732 | 0.0016559668907104525 |

Independent `math.fsum` reconstruction gives 2.22e-16 relative native/pure
agreement for each rule, with weighted absolute differences below 6e-16 relative.
However, order 2 to 4 changes the result by 0.2338%; no converged total is accepted.
The four native batches took 3.32 seconds and the two pure value runs 1.12 seconds
of active work. All value statuses are valid or physical zero; every raw
gradient status remains 7 (UNQUALIFIED), with zero derivative evaluations.

The original selected DMDISXSec integrator creates the owning Interaction clone.
A transparent delegate observes that actual pointer and uses its original
SkipProcess and NoNuclearCorrection flags, retaining the real kinematic check,
selected quark, providers, and target multiplicity Z=6 exactly once. Native
global W/Q2 limits are checked before any density call, and conditional limits,
flags, labels and restored state are checked at all 13416 requested nodes.
Full support is independently checked using lab-frame massive kinematics.

The parent Integral delegation and same-pointer nested charm route are source
proofs, not runtime interception. An initial copied-Interaction charm diagnostic
lost TObject flags and failed; both failed checks remain preserved. A separate
single direct charm call on the actual owning pointer confirmed zero while
restoring its complete state. No substitute process flags or charm model were
used. The adaptive owning Integral itself is intentionally not completed.

This result covers one selected row, not the 16-row native quark/sea sum, all 28
consumer derivatives, an arbitrary provider graph, or a complete tune. Separate
pure Q2/x refinements are the next bounded convergence diagnostic.

Evidence: [root acceptance](../../audit/continuous-campaign-2026-11-02/dark-dis-total-next/acceptance.json),
[independent node readback](../../audit/continuous-campaign-2026-11-02/dark-dis-total-next/stage2-value-result.json),
[sealed value candidate](../../audit/full-port-execution-2026-10-31/dark-dis-owning-value-pilot-stage2-v1/candidate.json).

The [selected dark-DIS value refinement](DARK_DIS_VALUE_REFINEMENT.md) now passes both empirical axis gates at q12/x12. The explicitly overlaid profile remains separate from native default XML aliases; gradients, the full channel sum and owning Integral/tune qualification remain open.
