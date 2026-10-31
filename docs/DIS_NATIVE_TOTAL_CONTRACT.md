# Native DIS total contract

The fresh `DISXSec::Integral` path differs from the ordinary direct density.
At the pinned GENIE source it copies the interaction, sets `kISkipProcessChk`
and `kINoNuclearCorrection`, then integrates the W,Q² measure. This behavior
is reproduced explicitly as a separate compatibility profile.

The [32-point native check](../audit/full-port-execution-2026-10-31/dis-general/total-flags-v2/summary.json)
confirms both consequences across EM electron/muon/tau branches and weak CC/NC:

- No-nuclear-correction removes the structure-function nuclear correction.
- Skip-process allows the nested Aivazis provider to pass its weak-process
  predicate for EM. Its arithmetic then supplies a nonzero charm subtraction.
  Both charged-lepton signs retain valence because neither is an antineutrino.
  This is native total-path behavior, not an independent physical EM charm model.

The native `Interaction` copy constructor does not copy transient TObject
control bits. The first diagnostic copied the interaction for a separate child
check without restoring those flags; that diagnostic failure and exact source
are retained in `total-flags-v1`. The corrected child check sets the requested
bits explicitly. The native total path likewise sets its own pair after copying;
caller assume-free flags are not automatically inherited by that fresh path.
The latter source consequence still needs an explicit numerical total check.

The default native integrator is adaptive, with relative tolerance 1e-4 and
maximum five million evaluations. The fresh path also sets an absolute tolerance
of one in units of 1e-38 cm². The read minimum-evaluation setting applies only
to the cached-spline construction branch. Existing free-nucleon spline-list
lookup and optional bare-cross-section caching are distinct contracts; this
profile disables bare precomputation and starts a fresh process.

`reference/dis_total_contract.cxx` records input flags, direct/child values,
resolved registries and optional native totals. It is separate from the sealed
direct-density oracle. `DirectCampaign` now accepts an explicit `native_profile`
identity; the literal default and existing cache identities are unchanged.
[Independent review](../audit/full-port-execution-2026-10-31/review-direct-native-profile/review.json)
checks that separation. A profile label does not prove its semantics; the
adapter source and receipts provide that evidence.

Pure fresh-total-compatible densities and support-split quadrature are being
validated. The flag check alone qualifies neither their values nor numerical
integrated totals. The reviewed direct densities and two CC finite bins retain
their own definitions and evidence.
