# Original port-heading status

**7 of the 22 original headings are complete.** Heading 5 was reopened and
the real EvtLib qualification for heading 3 remains deferred. The active
campaign covers headings 6, 7 and 8. As of November 19, original requirements
6.3, 6.4, 7.1, 8.1 and 8.4 have passed independent review. The
[campaign board](../../audit/heading-closure-6-7-8-2026-11-15/CLOSURE_BOARD.md)
links the evidence and remaining work.

The titles and numbering below are preserved from the comprehensive list given
on 2026-11-09 in chat `01a19366-095f-79c3-87ea-a0976c0ec873`, response
`msg_0208d6fe66570f38016af1c3bec9548191ab98c6b4bc9a84e7`. They are separate
from the P00-P19 dependency work-package numbering. Current acceptance comes
from the [current heading ledger](../../audit/heading-closure-6-7-8-2026-11-15/heading-progress.json).
The [previous closure report](HEADING_CLOSURE_3_4_5.md) retains its bounded evidence.

| Original number | Original heading | Current state |
| --- | --- | --- |
| 1 | Complete runtime inventory and configuration resolution — P00. | Complete |
| 2 | Close the full XML parameter catalogue. | Complete |
| 3 | Complete reference-build and external-asset coverage. | Pending real EvtLib asset; user deferred |
| 4 | Finish the common standalone interfaces — P01–P03. | Complete |
| 5 | Finish the current LocalFGM nuclear-QE workstream — P12. | Reopened: native empty-histogram accepted state |
| 6 | Complete general nuclear-model integration. | In progress; full heading |
| 7 | Finish Smith–Moniz and Nieves nuclear-QE coverage. | In progress; full heading |
| 8 | Complete form-factor, elastic, and free-QE domains — P10–P11. | In progress; full heading |
| 9 | Complete SuSAv2 and MEC coverage — P13. | Open |
| 10 | Finish RS/Berger–Sehgal/KLN/P33/MK and legacy SPP — P14. | Open |
| 11 | Finish MAID and Bosted–Christy coverage. | Open |
| 12 | Complete ordinary DIS and AGKY/KNO coverage — P15. | Open |
| 13 | Complete HEDIS, PDF evolution, and cache-generation dependencies. | Open |
| 14 | Complete coherent-pion and diffractive coverage — P16. | Complete |
| 15 | Complete CEvNS qualification. | Complete |
| 16 | Finish leptonic and IBD domains — P17. | Complete |
| 17 | Finish charm and strange-particle channels. | Open |
| 18 | Finish high-energy lepton, photon, and anomaly-gamma channels. | Complete |
| 19 | Complete exotic scattering — P18. | Open |
| 20 | Qualify real event-library assets and EX00 dispatch. | Open; shares the missing EvtLib prerequisite |
| 21 | Complete tune composition and generalized observables — P19. | Open |
| 22 | Finish cross-family validation, performance, and fitting acceptance. | Open |

## Heading 5 correction: native empty-histogram sampler

A [sealed native witness](../../audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-local-empty-native-v2/summary.json)
shows that ROOT returns p=0 for finite empty LocalFGM histograms and the native
model accepts the state, including on fresh objects. The public histogram has
no normalized density; that does not make the generated-state law invalid.
The earlier blanket disposition was wrong. [Reopening evidence and requirements](../../audit/heading-closure-6-7-8-2026-11-15/heading05-reopened-local-empty.json)
supersede the prior full-heading closure. Its nonempty-histogram proofs remain
reusable. The shared sampler compatibility implementation now includes this
atom, but full owning folds, moving-boundary derivatives and independent review
must pass before heading 5 is accepted again.

## Pending EvtLib qualification: heading 3, shared prerequisite for heading 20

User decision on 2026-11-13: keep this item pending and move on to other headings.
The user has no real library. No asset search, acquisition or numerical campaign
is currently launched. The existing heading-3 acceptance contract is unchanged;
synthetic fixtures remain diagnostic and heading 3 is not counted as complete.

Resume when a provenance-backed real EvtLib ROOT library is available. Retain
its origin, generator/version, target/probe/current and energy coverage, units,
file hash and reproducible acquisition/extraction recipe. For heading 3, qualify
the total-cross-section graphs against the pinned native loader and Integral:
channel routing, units, interpolation/extrapolation, knots and derivative status,
missing channels, reconfiguration and portable standalone execution. Preserve
receipts and obtain independent review before accepting the heading.

A faithful graph extraction must remain tied to the real original asset.
Final-state event sampling is outside this inclusive-cross-section port.
Heading 20 additionally retains its own actual EX00 construction and
interaction-list dispatch obligations; satisfying heading 3 alone cannot close it.

## Active campaign: full headings 6, 7 and 8

The user authorized implementation on 2026-11-15. The
[frozen acceptance contract](../../audit/heading-closure-6-7-8-2026-11-15/contract.json)
and per-heading matrices preserve every original obligation. Root owns heading 6
and integration; two Sol agents own 7 and 8. Subordinate results do not increment
the completed count. See [campaign status](HEADING_CLOSURE_6_7_8.md).

- **6. General nuclear-model integration:** connect all in-scope BR, LocalFGM,
  EffectiveSF, 2D spectral-function, SF1d and NuclearModelMap measures to their
  appropriate folds, preserving correlated removal energy, binding, boosts,
  Pauli blocking, species normalization and XML dependence. Account for target
  assets, map reconfiguration, empty outer histograms and generated-state
  envelope discrepancies. The accepted LocalFGM heading-5 evidence is reusable
  only where its source and domain contracts match.
- **7. Smith-Moniz and Nieves nuclear QE:** finish light/free-target, threshold,
  mass and kinematic branches, checked integrals and owning totals; complete
  Nieves physical state/radial averaging, Coulomb/Q-value composition and
  derivative qualification, including the averaged-provider continuation.
- **8. Form-factor, elastic and free-QE domains:** finish remaining providers,
  currents, targets, transverse-enhancement consumers, Galster/z-expansion and
  strange-transition dependencies, nuclear Rosenbluth/Ahrens folds, actual
  free/nuclear Hybrid routing and outgoing-lepton/bin observables. Preserve
  native ZExpEL-default and unsplit COM-total defect dispositions.

Rationale: these headings build on the accepted common interfaces, XML catalogue,
asset work and LocalFGM fold, and address shared dependencies of later physics
families. Heading 6 leads nuclear integration. Provider/free-target work in 8
and model-specific work in 7 can proceed alongside it, but their final nuclear
acceptance depends on the relevant heading-6 integrations. This is substantial
physics work; no fast closure or runtime estimate is asserted.
