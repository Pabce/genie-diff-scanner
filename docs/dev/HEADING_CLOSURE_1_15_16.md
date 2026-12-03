# Original-heading closure campaign: 1, 15 and 16

The user authorized completing these **original remaining-work headings in
full** on 10 November 2026. The preceding seven batches delivered 21 smaller
subprojects; they did not close any of these original headings. Intermediate
work below never increments the completed-heading count.

The immutable starting requirements and owners are in the
[closure contract](../../audit/heading-closure-2026-11-10/contract.json).

| Original heading | Owner | State |
| --- | --- | --- |
| 1. Complete runtime inventory and configuration resolution | Root | Complete; independently reviewed |
| 15. Complete CEvNS qualification | Sol | Complete; independently reviewed |
| 16. Finish leptonic and IBD domains | Sol | Complete; independently reviewed |

All three original headings are closed against the pinned GENIE reference.
This is **3 of the original 22 headings**, with 19 remaining; it is not a
percentage estimate of implementation effort. The earlier 21 subprojects remain
partial contributions under their original headings. These original numbers
are separate from the P00–P19 dependency work packages: completing CEvNS does
not close the broader coherent/diffractive P16 package, and completing leptonic
and IBD work does not close all strange/high-energy work grouped under P17.

| Heading | Closure evidence |
| --- | --- |
| 1 | [Runtime inventory report](RUNTIME_INVENTORY_CLOSURE.md): 86 tune/configuration exports, 23,102 native cases including helpers, all 69 old default graphs reconciled, and 1,694,336 full/inclusive enumeration rows compared. Native-invalid and unavailable components remain explicit physics prerequisites. |
| 15 | [CEvNS report](../../audit/heading-closure-2026-11-10/heading15-cevns/REPORT.md): all 3,351 catalogue nuclei, all source-defined density branches, checked recoil/bin/total/flux observables and active XML operators; loose native numerics and converged physics remain separate. |
| 16 | [Leptonic/IBD report](../../audit/heading-closure-2026-11-10/heading16-leptonic-ibd/REPORT.md): native ownership, clone-bit and isotope-map semantics, source-complete IBD routing, recoil/angle/bin/flux and XML operators; all 2,992 Bardin mesh observations and 1,790 density rows pass after correcting arithmetic order. |

The final shared regression passed 47 tests with unchanged source during each
run, covering the existing compiled interfaces, GVLE, C12 and component/flux
composition. The native reference and scanner were read-only. The exact
ordered Bardin numerical profile is qualified on the recorded Darwin arm64,
CPU/x64 JAX runtime; other runtimes retain its explicit numerical guard and
the separately converged profile. No full nominal tune or full-XML tune was
promoted: the four existing bounded GVLE profiles and the C12 acceptance
remain unchanged. [Integrated acceptance](../../audit/continuous-campaign-2026-11-02/original-heading-closure-review/acceptance.json)

Heading 1 includes actual factory/LoadConfig and interaction enumeration across
the inventoried baseline, tuned and nondefault configurations, with all 69
unresolved default graphs reconciled. Inventory accounting does not qualify
physics or fix missing assets for other headings.

Heading 15 includes broader target/kinematic/XML coverage, actual dispatch,
checked observables and operators, native loose-moment behavior, owning-total
absolute tolerance and near-zero assertions. Additional point anchors alone
cannot close it.

Heading 16 includes the remaining NuElectron, IMD/annihilation, Bardin and IBD
recoil/bin/flux, energy/threshold and dispatch domains, all-target IBD-map
accounting, native clone-bit and isotope-key behavior, KLV's total-only contract,
and actual Bardin adaptive status/error evidence.

Native-invalid, placeholder and out-of-scope cases need source and runtime
proof. Unimplemented valid physics, unavailable assets, numerical failures and
insufficient validation stay open. No absent implementation becomes a passing
zero derivative or an invented native restriction. Keep literal compatibility
and separately named physical projections distinct.

Each completed heading has a requirement-to-evidence matrix and independent
review. Review findings inside the original scope were repaired before closure,
including native QAG early exits, Bardin mesh arithmetic, eager IBD child
construction and finite-input failure statuses. The C12 regression remains the anchor;
GENIE and the scanner remain read only. Work uses at most two Sol agents,
bounded numerical units, a shared lock and exact-identity resume checkpoints.
