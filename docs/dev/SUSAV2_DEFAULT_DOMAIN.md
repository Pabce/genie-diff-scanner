# Named SuSAv2 QE over the default integration domain

This package extends the existing `qel_tensor_totals.integral` evidence to one
full outgoing-lepton rectangle: Ar40, electron PDG 11, incident total energy
1 GeV, named `genie::SuSAv2QELPXSec/SuSAv2`, `Model-Config=1`, SuSA Fermi
table, and no optional QvalueShifter. It preserves every accepted production
source byte. This is the **default integration domain of the named configuration**;
native construction of the algorithm's `Default` configuration remains a
separate failure documented in [the general port](QEL_SUSAV2_GENERAL_PORT.md).

The resolved G21 `NSV-Q3Max` is 2 GeV. Because E is below that value, the
literal `MECXSec` rectangle is Tl=[0,0.9994890010539] GeV and cosine=[-1,1].
It is a moving rectangle in general, not a sharp q3 veto. Here NSV-Q3Max is
locally inactive and its exact zero partial is retained and checked. No new
claim about the E=Q3Max branch or general rectangle derivatives follows.
Clipped q0 support exported by the observer is distinct from this full
outgoing-lepton rectangle. The actual incoming momentum is
sqrt(E²−me²); native guard geometry and the q3/(E kout) Jacobian use E.
The native stationary QE threshold retains separate hit/recoil masses and
omits the incoming mass-squared subtraction in its source convention.

Electron proton and neutron contributions are separate required profiles.
The native interaction-list generator emits both rows; the selected tensors
and the source Z/2,N/2 factors yield native multipliers 9 and 11 for actual
hit populations 18 and 22. Each child is already per nucleus. A validated
p+n sum therefore uses unit additional weights. No extra Z,N or A factor
is introduced. `GEVGDriver::XSecSum` adds max(0,child) for each interaction;
that clamp is inactive for the positive children certified here. This is
not an unrestricted signed native-composition claim. Fixed XML identities select Ar40/C12 removal energies and
the **Ca40 proton** kF record for Ar40, together with the C12 proton record.

| Selected contribution | Pure refined integral, GeV^-2 per nucleus |
| --- | ---: |
| EM proton | 0.25287914305176357 |
| EM neutron | 0.020348669248039616 |
| Required positive p+n sum | 0.2732278122998032 |

The six active continuous XML consumers per species are EM rate scale,
EM Q² cut, Ar40 and C12 removal energies, and the two selected proton-record
kF values. The seventh retained coordinate, NSV-Q3Max, is locally inactive.
The nominal applied EM cut is the native .02 GeV² fallback. The derivative
campaign explicitly inserts the optional `CommonParam/Kinematics` registry
and checks each perturbed readback and actual applied cut. That insertion
does not become a nominal tune XML read. CKM, other removal entries, optional
shifts, discrete table/configuration choices, stochastic integration settings
and tensor-internal physics are not fabricated active EM coordinates.

## Independent references and execution

The [pure-first pilot](../../audit/full-port-execution-2026-10-31/susav2-default-domain/pilot-v1/summary.json)
checks complete Gauss4→8 values and all seven Jacobian columns before any
new native work. Maximum value refinement is 1.37e-15 and gradient refinement
1.04e-13, at unchanged 3e-6 gates. It binds the original EM tensor hashes,
their existing `g21_verified_zero_tail` compatibility policy, and the verified
saved nominal native configuration used to construct the new inputs.

The first independent cell-split native GSL attempt exhausted its fixed
five-million density-call cap on the proton profile. Its
[failure](../../audit/full-port-execution-2026-10-31/susav2-default-domain/native-v1/pilot-failure.json)
and original logs remain preserved and unaccepted. Neither the cap nor the
domain was changed to hide it. A separately reviewed observer derives native
tensor-cell geometry and Gauss2/4 rules from native tensor/configuration
readbacks and calls actual native `XSec(Tl,cos)`. It imports no JAX geometry.
Every native-generated q0,q3,weight,density row is retained in a lossless
canonical archive, with both compressed and original byte hashes. Each chunk
is independently reconstructed and its panel coverage checked.

The [native nominal pilot](../../audit/full-port-execution-2026-10-31/susav2-default-domain/fixed-native-v1/pilot-summary.json)
checks both species separately. Each has 1,221 outer panels, 914,648 Gauss2
nodes and 3,658,592 Gauss4 nodes. Maximum native Gauss2→4 value refinement is
3.24e-8, and native fine versus pure fine discrepancy is 1.71e-15, below the
unchanged 3e-6 gates. The empty-support regression applies an explicit large
removal shift and verifies zero panels, nodes and density calls.

A separate [saved-only geometry review](../../audit/full-port-execution-2026-10-31/susav2-default-domain/guard-measure-v1/result.json)
integrates max(0,q3_hi−q3_lo) in q0 using only the exported rectangle,
cut, masses and the original hash-bound tensor support. It uses no native
cell partitions or density evaluations. Its guard area is
0.9536716964270701 GeV²; sums of all observed native weights agree within
8.27e-12 at order 2 and 2.33e-16 at order 4 for both species. This independently
checks full coverage and measure, apart from density agreement.

The [order-2 Jacobian cost gate](../../audit/full-port-execution-2026-10-31/susav2-default-domain/order2-refinement-v1/summary.json)
checks all seven columns against the accepted fine rule before using cheaper
native FD rules; maximum scaled gradient difference is 6.96e-8 at the same
3e-6 gate. Two-step native derivatives use scaled steps 1e-3 and 5e-4 at an
unchanged 3e-5 gate. Native order-2 checks compare against both pure order 2
and accepted pure order 8. The retained native order-4 checks also compare
against saved pure orders 4 and 8 through an explicit readback bridge. The
already completed fine proton EM-cut stencil remains fine; other coordinates
start at order 2, with a fine fallback only after a saved diagnosed failure.
The per-request order remains explicit.

Ten [isolated raw-kernel executions](../../audit/full-port-execution-2026-10-31/susav2-default-domain/isolated-v1/summary.json)
check direct call, outer JIT, full Jacobian, direct JVP and VJP for both species.
Their maximum scaled discrepancy is 7.58e-15. Fresh `python -I` processes
use a minimal environment and temporary HOME/cwd; an audit hook rejects
native imports/libraries, process creation, reference/audit reads and native-tree
reads except the explicitly declared original tensor. Product paths forbid
dense Jacobian construction. Raw derivative status remains `UNQUALIFIED` and
error estimates remain unavailable; these external numerical receipts do not
rewrite the production status contract. Three existing total-domain tests
cover measure, live rectangle geometry, invalid/missing inputs and threshold
physical zeros.

The [tiered native derivative campaign](../../audit/full-port-execution-2026-10-31/susav2-default-domain/fixed-native-tiered-v1/fd-summary.json)
passes all 14 species-coordinate occurrences at two steps (28 checks),
including the two locally inactive NSV occurrences. Maximum scaled FD
discrepancy is 1.013e-6 against the unchanged 3e-5 gate. Twenty-six checks use
native order 2; the two retained proton EM-cut checks use native order 4.
No coarse coordinate failed and no order escalation was needed.

The [integrity seal](../../audit/full-port-execution-2026-10-31/susav2-default-domain/seal-v1/seal.json)
independently reconstructs 71,342,280 retained native density rows and all
derivative arithmetic. Its 80 chunk records reference 72 unique canonical
row archives, including the unchanged reused fine chunks. It binds 1,402 file
identities; minimum chunk cap headroom is 20.0592%. The global archive index
matches every chunk without repair, and no duplicate raw row files remain.
The explicit matched-order readback bridge labels the original pure-8
reference in retained order-4 records and additionally checks saved pure 4.
The positive required p+n sum passes its 14 reconstructed two-step checks
with maximum scaled discrepancy 9.711e-7. This package is ready for separate
saved-result review; no independent-review result is asserted here.

No complete tune or stochastic owning `MECXSec::Integral` closure is claimed.
Every heavy unit uses the shared blocking compute lock, meaningful 20-second
stdout heartbeats, identity-bound atomic checkpoints, and a two-second fair
handoff. Native observed chunks are capped at two million density calls and
planned below 80% of that cap. Original partial and failed work remains
inspectable; identical inputs resume verified completed units.

Reproduce or resume the saved numerical tiers from the repository root:

```bash
.venv/bin/python scripts/pilot_susav2_default_domain.py
.venv/bin/python scripts/refine_susav2_default_domain_order2.py
.venv/bin/python scripts/validate_susav2_default_domain_isolated.py
source /Users/pbarham/opt/genie-dev/setup_m5.sh
unset GXMLPATH GXMLPATHS GENIE_REWEIGHT GENIE_PDG_TABLE GALGCONF GUSERPHYSOPT
.venv/bin/python scripts/validate_susav2_default_domain_fixed.py --phase preflight
.venv/bin/python scripts/validate_susav2_default_domain_fixed.py --phase pilot
.venv/bin/python scripts/validate_susav2_default_domain_tiered.py --phase fd
.venv/bin/python scripts/archive_susav2_default_domain_nodes.py
.venv/bin/python scripts/review_susav2_default_domain_guard_measure.py
.venv/bin/python scripts/seal_susav2_default_domain.py
```

Observer build receipts under `observer-v1` and `fixed-observer-v1` contain
exact commands and reviewed source/binary hashes. Their build scripts create
separate observer binaries and do not rebuild or modify GENIE. Completed
observed-node archives are canonical; the new tiered driver resolves these
archives when resuming. The older interrupted all-fine FD driver is preserved
for provenance and is superseded by the tiered driver for continuation.
