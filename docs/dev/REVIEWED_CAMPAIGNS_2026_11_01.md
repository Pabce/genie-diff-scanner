# Reviewed component campaigns — 1 November 2026

Six completed campaigns have passed a fresh review of their saved native outputs, finite differences, refinement evidence and standalone operators. The review checked 2,870 native receipts and 1,270 finite-difference comparisons, and inspected 14 isolated executions. No new scientific runs were needed.

[Acceptance record](../../audit/resume-tranche-2026-11-01/reviewed-profiles-seal.json) · [Review report](../../audit/completed-campaign-review-2026-11-01/REPORT.txt) · [Recomputed results](../../audit/completed-campaign-review-2026-11-01/results.json)

| Profile | Scope | Maximum scaled derivative discrepancy | Original gate |
| --- | --- | ---: | ---: |
| nuclear_Ahrens | Four Velocity0/2 nominal-table/LocalFGM stationary nuclear profiles; 3840 values; 80 owning XML occurrences plus four table-cell/two radius occurrences at 32 Ar40 derivative states. | 9.3084e-12 | 3e-05 |
| single_kaon_outgoing | NN/NP/PP single-kaon outgoing-lepton projection at six C12 numu points; six XML controls plus shared logE/Tl/cos offsets per reaction; 64/32 to 128/48 quadrature refinement. | 5.13101e-11 | 3e-05 |
| synthetic_EvtLib | Total-only synthetic 15-graph asset contract: 638 dispatch rows, 297 graph-present, 143 missing-asset, 198 unsupported-current; 35 regular independent energy coordinates. | 2.19999e-11 | 3e-06 |
| stationary_Nieves_RPA | Two stationary signed-muon C12 E2 derivative states, all47 coordinates, BR Lindhard/global LocalFGM Pauli providers, RPA on and Coulomb/Qshift/debug off; matched42-interval topology evidence. | 1.75368e-06 | 3e-06 |
| physical_RES_totals | Six E3 free-hit CC/NC RESXSec fresh totals; normalized RS/BRS composition and explicit shared-width cache profile, 24 CC plus23 NC coordinate occurrences. | 1.12314e-05 | 3e-05 |
| MAID_fallback | Named UseRSFallback ordinary-provider density on56 E4 p/n electron points;393 regular coordinates:380 namespace-aligned inherited parent columns plus13 owning fallback columns. | 1.63603e-05 | 2e-05 |

Each discrepancy uses its campaign-specific normalization. These numbers are acceptance checks, not model uncertainties or universal error bounds. Runtime raw kernels keep their existing unqualified gradient/error statuses; the saved acceptance applies only to the stated profiles.

## Exclusions

- **nuclear_Ahrens:** nuclear averages; mass derivatives; full integrals; complete GDM18 tune.
- **single_kaon_outgoing:** other masses and support cells; finite bins/full totals; new exact-azimuth module; full tune.
- **synthetic_EvtLib:** nominal external event-library asset; graph-node/topology derivatives; differential density; EX00 tune qualification.
- **stationary_Nieves_RPA:** nuclear averages; Coulomb and Q-shift branches; generic active-root derivatives; owning native total/full tune.
- **physical_RES_totals:** arbitrary resonance sums; unequal-width cache histories; cached splines; nuclear folds; full tune.
- **MAID_fallback:** 48 availability-boundary coordinates; moving energy/support/integrals; general target/mass coverage; full tune.

## Evidence reconciliation

The Nieves derivative summary retains its historical `topology_proof_pending` flag. The later [topology identity](../../audit/full-port-execution-2026-10-31/nuclear-nieves-stationary-medium/topology-v1/identity.json) binds the exact derivative campaign, and the [completed topology record](../../audit/full-port-execution-2026-10-31/nuclear-nieves-stationary-medium/topology-v1/summary.json) covers its 42 intervals. The acceptance record links this evidence without rewriting the older receipt.

MAID fallback uses 393 regular coordinates, including 380 inherited parent columns matched by exact namespace and nominal values. The 48 availability-boundary coordinates remain excluded. The previously failed column-order comparison and its processing repair are preserved.

## Programme status

No complete model or nominal/full-XML tune is certified by these entries. The [GVLE18 Default free-H anti-nue total profile](TUNE_GVLE_FREE_H_PORT.md) at three energies, with seven live consumer-specific controls, has now passed independent saved-results review. It is recorded separately from global tune completion.

Following the usage review, the coordinator remains Astra Extra High. The current tranche permits at most two subagents: Sol for substantial implementation and Luna for routine inventory/checks. Fresh agents receive short task-specific context. Heavy scientific work remains serialized with progress and checkpoints. Usage and achieved scope are reported at the tranche boundary; new families are not opened automatically.
