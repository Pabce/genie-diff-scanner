# Original heading 1: concrete runtime inventory

This campaign closes original heading 1 by replacing unresolved declarative
graphs with recorded native construction and interaction enumeration. The
all-tune reconciliation and independent review passed. It does not change
physics, gradient, tune or performance qualification for the other headings.

The frozen input is the existing inventory of 55 cross-section class candidates,
43 baseline configurations and 43 distinct tuned configurations at GENIE commit
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`. The audit includes every named
configuration of those classes, not just `Default`. Class discovery is separate
from constructibility: an inherited base, disabled build component and a native
placeholder are all visible candidates, with different dispositions.

## Executed scope and evidence

The [case plan](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/case-plan.json)
contains 18,482 fresh-child factory/list requests across all 86 configurations:
11,774 declared model/configuration/tune combinations, additional explicit
class-Default absence probes, and every named event-generator list plus the
actual default list. The [route plan](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/route-case-plan.json)
adds 4,547 named event-generator configuration requests. Another 73 direct
helper probes cover every node in the 69 formerly unresolved default graphs.

Every available interaction enumerator is called on the same 16-target,
14-probe matrix: electron, bare proton/neutron, H1, D2, He3, He4, Li7, C12, N14,
O16, Al27, Ar40, Ca40, Fe56 and Pb208; all neutrino and charged-lepton flavors
and signs, plus dark-particle signs. Missing native PDG entries are explicit.
The energy is 10 GeV (or above the probe mass). The pinned enumerator source
does not branch on beam energy; threshold and differential physics validation
belongs to the individual physics headings. Enumeration is not `ValidProcess`
or a nonzero-cross-section assertion.

The full-list path calls `AlgFactory`, `EventGeneratorListAssembler` and the
actual interaction generators. The additional inclusive path reproduces
`EventGenerator::Configure` registry precedence and calls its real `ILstGen`
through `SubAlg`, without constructing event-record and transport modules.
It records the selected `XSecModel@...` and joins it to the separately executed
cross-section factory case. For every successfully constructed full driver,
reconciliation compares its complete registry, enumerator, selected model and
all 224 probe-target interaction lists against that inclusive path. This
distinguishes an event-only build failure from an unavailable inclusive model.

The machine-readable products are
[inventory dispositions](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/inventory-dispositions.json),
[inclusive routes](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/inclusive-routes.json),
[default-graph reconciliation](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/default-graph-reconciliation.json),
and [IBD configurations](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/ibd-all-tune-configurations.json).
Each record links its exact native request, exit status, log, stage, resolved
configuration and successful output where available. Required default physics,
named alternatives and unselected configurations remain distinct.

All 23,029 factory/list/route cases and 73 helper cases are accounted for,
with no unexplained failure or missing model mapping. The successful full-list
path contains 2,522 lists, including 52 actual Defaults. Its 7,564 generator
comparisons cover 1,694,336 probe-target rows and match the separate inclusive
path exactly. Remaining unavailable/invalid model and event dependencies keep
their explicit dispositions; their presence is not a physics success.
[Independent review](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/independent-review.md)

## Disposition rules

`native_available` means that native construction or enumeration succeeded. It
is an availability result, with no automatic numerical qualification. Missing
dictionaries remain unavailable-build dispositions; they are not empty physics
models. Missing mandatory keys/Common blocks are native-invalid configurations
under the pinned tune, not requests to synthesize settings. Timeouts and
unexplained failures prevent inventory closure.

`BSKLNBaseRESPXSec2014` is a shared base with protected constructors requiring
a name, not a public default-constructible factory model. Its deliberately
isolated default probe reproduces the factory's unchecked-null crash. Concrete
derived models have their own construction receipts. The source-zero Martini
model and event/decay dummy classes keep their placeholder/out-of-scope
class-level dispositions; no zero-rate physics validation is inferred.
`EvtLibPXSec` retains its total-only asset-provider contract and aborting
differential interface.

Most old graph failures refer to `AGCharmPythia6Hadro2023/Default`, selected as
the DIS final-state hadronizer. Direct native construction resolves its identity
to `AGCharmPythiaBaseHadro2023/Default`: the factory uses the derived no-argument
constructor, which passes one string to the base's configuration-taking
constructor. Its parameters therefore resolve
under the base identity. This is an event-only graph edge, and its actual
factory outcome is recorded separately for every affected tune. Two GPRD
configurations also reference the MEC scaling nodes. Those are inclusive
dependencies: actual `LoadConfig` succeeds by inheriting the active tune's
`Default` registry when the requested named set is absent, as prescribed by
`Algorithm::FindConfig`. Both requested isotope configurations are checked
against that full default registry. They receive explicit native-fallback
dispositions, not the hadronizer exemption or invented isotope parameters.
This resolves the graph accounting; the separately recorded GPRD owning MEC
factories still fail their native configuration. Their physics remains open.
Likewise, unavailable dark-particle PDG entries describe this nominal process
and build. Explicit dark mass/mediator and optional-build profiles have their
own existing development-oracle receipts and are not universally excluded.

## Recovery, identity and reproduction

All native/build units use `out/full-port-heavy.lock`, a maximum 120-second
held unit, progress output, atomic per-case receipts and an unlocked handoff.
Native writes to GENIE and the scanner are denied by the macOS sandbox.
No events, cross-section evaluations or total integrations are requested by
this inventory observer. Source/XML/PDG/build and library identities are pinned.

The first reader streamed its TSV across `fork`; child exit paths could change
the shared stream position. The replacement preloads and closes that stream
before forking. Every existing receipt was checked against the frozen request
metadata; malformed requests were quarantined. Successful matching cases were
retained only after proving that the native child implementation was unchanged.
[Recovery evidence](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/request-stream-recovery.json)
and both observer versions remain available. An initial controller argument
failure is also retained, with its conservative reserved charge explicitly
separated from measured execution time.

Independent review also identified two weaknesses in the original controller's
future recovery behavior. The hardened controller passes its lock descriptor
to children, verifies existing tune manifests before reuse, and seals completed
unit artifacts before releasing the lock. Interrupted unsealed files are
preserved for explicit saved-only recovery. Six integrity checks exercise
tampered output, changed input identity, valid tune/unit reuse and unsealed
rejection. The [controller source bridge](../../audit/heading-closure-2026-11-10/heading01-runtime-inventory/controller-hardening-bridge.json)
retains the exact original scripts; no successful native cases were replayed.

From the repository root, initialize the pinned native runtime, unset XML and
PDG overrides, then run `campaign_v2.py`, `campaign_routes.py`, and
`campaign_helpers.py` in the audit directory. Existing verified cases are
reused; new case requests run in fresh child processes. `reconcile.py` requires
all expected receipts and checks the actual/inclusive route equivalence.
`archive.py` losslessly packages the original files and verifies every restored
byte; `archive.py --verify-only` checks the portable archives. Original native
files stay local. The final acceptance receipt records the independent review
and confirms that the C12 and tune-qualification gates remain unchanged.
