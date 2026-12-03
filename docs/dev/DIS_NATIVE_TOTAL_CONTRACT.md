# Native DIS total contract

The fresh `DISXSec::Integral` path differs from the ordinary direct density.
At the pinned GENIE source it copies the interaction, sets `kISkipProcessChk`
and `kINoNuclearCorrection`, then integrates the W,Q² measure. This behavior
is reproduced explicitly as a separate compatibility profile.

The [32-point native check](../../audit/full-port-execution-2026-10-31/dis-general/total-flags-v2/summary.json)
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
The retained EM native-total pilot also confirms that the caller assume-free
flag produces exactly the same fresh total as the ordinary caller.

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
[Independent review](../../audit/full-port-execution-2026-10-31/review-direct-native-profile/review.json)
checks that separation. A profile label does not prove its semantics; the
adapter source and receipts provide that evidence.

`models.dis_native_total.qpm_fresh_integrand` now has bounded native-value
and XML evidence. The [39-point pilot](../../audit/full-port-execution-2026-10-31/dis-general/total-integrand-pilot-v1/summary.json)
checks both the complete density and its separate charm child, including
EM/CC/NC, charged-lepton signs, off-shell mass, quark masks and support zeros.
The [XML profile](../../audit/full-port-execution-2026-10-31/dis-general/total-integrand-xml-v3/summary.json)
checks all 27 represented consumer coordinates at two steps over 32 points.
Its explicit SF/PDF floors separate otherwise inherited consumer occurrences.

One coarse SF Charm-Mass difference crossed a genuine ROOT PDF triangle.
The failed difference is retained; accepted smaller steps verify unchanged
slow-PDF cell/triangle topology, without changing the gradient gate. A nominal
floor-alias fixture was also retained with its correctly rejected independent
consumer mutation. Neither diagnostic is promoted.

The [source review](../../audit/full-port-execution-2026-10-31/review-dis-native-total/source-review.json)
checks the distinct native equations and flags. The
[isolated execution check](../../audit/full-port-execution-2026-10-31/dis-general/total-integrand-standalone-v1/result.json)
passes 12 eager/JIT/JVP/VJP cases without native imports, images, calls or
reference-tree reads. Eight focused tests cover direct-bin helpers and the new
fresh-total profile. An [exact bridge](../../audit/full-port-execution-2026-10-31/dis-general/integral-geometry-bridge-v1/summary.json)
shows that the existing two CC finite-bin values and all their XML gradients
are bit-identical after adding optional EM-charm partition geometry.

`models.dis_native_total_integrals` is an unqualified raw quadrature prototype.
It uses the fresh-total integrand and explicitly adds its EM-charm PDF/support
partitions. Full totals and their derivatives still require independent numerical
qualification. An initial native scaled-tolerance experiment failed refinement
(including a returned zero total) and is retained in `native-totals-v1`; native
integrator status was subsequently inspected using a separately identified
[observer of the same fresh setup](../../audit/full-port-execution-2026-10-31/dis-general/native-total-status-v1/summary.json).
It calls the native W,Q² density and exports ROOT's status, error estimate and
evaluation count. It does not replace GENIE's implementation.

For the E=10-GeV C12/proton diagnostic, the default EM total is
0.04748436591 GeV⁻². Scaling the density by 10⁶ and 10⁹, then dividing the
result by that factor, reduces the effective absolute tolerance without changing
the integrand. Both tight profiles reached 4,999,989 evaluations: the first
returned zero with status 0 and a nonzero error estimate; the second returned
0.04748170601 with status 1. This inconsistent refinement is unqualified. The
cause of the status-0 zero is not established here.

The analogous CC/NC tight profiles also reached the evaluation cap with status
1. Their default totals differ from the tighter estimates by approximately
1.38% and 1.99%, respectively. Those estimates are diagnostic, not accepted
reference values. Status 0 alone, or agreement between two capped estimates,
does not satisfy the numerical qualification contract.

The separate pure full-support CC pilot agrees with native density evaluations
at all quadrature nodes, but its initial 6→8 and subsequent 12→16 value
refinement checks missed the unchanged 3e-7 gate. Completed native vectors and
rules are retained and reused only after their source/profile identities match.
Full-integral XML differences and wider projections remain open. The ordinary
direct densities and finite bins retain their own definitions.
