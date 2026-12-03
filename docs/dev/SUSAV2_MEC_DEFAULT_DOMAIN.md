# SuSAv2 MEC EM full/default outgoing-domain projection

The new `models.mec_tensor_totals` helper integrates one inclusive SuSAv2 MEC
EM density over the outgoing-lepton rectangle used by native
`MECXSec/Default`. This is a direct configured profile. It does not execute
native stochastic `Integral`, cached total splines, event generation, or a
complete tune. Its raw derivative status remains `UNQUALIFIED`; external
receipts qualify only the explicitly tested Ar40 electron, E=1 GeV baseline.
Existing C12, general-target finite-bin, compiled MEC, and QE source files are
unchanged.

## Selected interaction and normalization

The reference checkout is GENIE
`b230cbdd6b35bedcd0725cd0962a9ff57d58d695`, tune namespace
`G21_11a_00_000`. G21 `ModelConfiguration.xml` selects
`SuSAv2MECPXSec/Default` for `EventGenerator/MEC-EM`, and the G21 event-generator
registry binds `MECInteractionListGenerator/EM-Default`. The selected list
registry has `is-EM=true` and `SetDiNucleonCodeEM=false`. Each native observer
request actually invokes that list generator and rejects any result other than
one hit-unset EM MEC interaction. This establishes the inclusive interaction
semantics; it does not qualify unrelated event-generator modules.

The native MEC density always chooses C12 `MEC_EM`. It reads a pair flag but
does not use it to select a component in `XSec`; summing the same inclusive
tensor over NP/NN/PP entries would duplicate the response. The baseline is
therefore evaluated exactly once. The per-nucleus target factor is
`A/12 * (kF_target/kF_C12)^2`, without an additional pair, proton, or neutron
multiplicity. For Ar40 the SuSA proton table resolves the target to the Ca40
entry `1000200400`; the live reference entry is C12 `1000060120`.

The only external tensor used here is the original EM asset, SHA-256
`3da5eb0dfb8a5965c8b01b8ab64818af39e0ded3bcdd694b4d38f298c4f48cd2`.
No weak diagnostic asset is used or promoted. Optional QvalueShifter and
MECScaleVsW profiles are explicitly refused by this full-domain helper.

## Domain, measure, and live controls

For a hit-unset MEC interaction, native `KPhaseSpace::Threshold` is the final
lepton mass and `IsAboveThreshold` compares laboratory incoming energy to it.
Native `MECXSec::Integrate` returns zero below threshold. Above threshold it
integrates `dTl dcos(theta)` with upper limits `E-ml` and `1`. If `E < qmax`,
the lower limits are `0,-1`; otherwise they are
`sqrt(ml^2+(E-qmax)^2)-ml, sqrt(1-(qmax/E)^2)`.
Thus `NSV-Q3Max` constructs an outgoing rectangle, rather than imposing a
sharp transfer veto. Its actual resolved child-registry value is 2 GeV here;
the entire outgoing rectangle applies at E=1 GeV and its local derivative is
exactly zero. Tests independently check a truncated rectangle with an active
NSV derivative and moving Q2 cut.

The guard coordinate uses incoming momentum **E**, while tensor contraction
retains physical incoming momentum `sqrt(E^2-mi^2)`. The push-forward Jacobian
is `q3/(E*p_out)`. Both axes of the tensor, their shifted support, the Q2 cut,
and physical/guard knot crossings partition the integral with live endpoints.
The EM energy shift is `2*Eb_Ar-4*Eb_C`. The result has natural units GeV^-2
per nucleus. No fitted normalization or smoothed boundary is introduced.

All seven selected continuous coordinates are live: EM rate, EM Q2 minimum,
C12 and target kF entries, C12 and Ar removal energies, and the selected
integrator's NSV-Q3Max. Unknown or inactive coordinate keys are rejected.
Other removal-energy branches, CC/NC rates and weak CKM are inactive in this
selected EM Ar profile; their registry presence is not an active derivative.
Numerical rule order, native VEGAS tolerance/evaluation cap and algorithm
selectors are numerical/discrete choices, not differentiable physics controls.
Native `split-integral` is read but does not alter this `MECXSec::Integrate`
implementation. The observer inserts an optional EM cut into the actual
CommonParam/Kinematics registry and independently exports its applied value;
no helper XML is assumed to change a hard-coded cut.

Missing assets, malformed inputs, physical zeros and unassessed numerical
accuracy remain distinct. Missing-asset gradients now carry the same failure
status as values. This correction changes only the early missing-tensor return;
the original helper is archived and its valid-tensor branch is byte-identical.
Saved valid science is reused through an exact source bridge, without expensive
replay.

## Qualification and cost discipline

Evidence lives under
[`susav2-mec-default-domain`](../../audit/full-port-execution-2026-10-31/susav2-mec-default-domain).
Pure Gauss2-to4 passes values but misses the unchanged all-coordinate Jacobian
gate (`9.11e-6` versus `3e-6`). That failure is retained in `pure-v1`.
Gauss4-to8 gives value refinement `9.47e-12` and scaled full-Jacobian refinement
`2.85e-10`; Gauss3-to8 gives `2.25e-9` and `4.33e-8`, respectively. This
supports native Gauss3 finite differences without promoting the failed
Gauss2 derivative rule.

Independent native cell geometry and actual `XSec` density rows are retained
for every vector. Native nominal2/4 uses 923,808 / 3,695,232 density evaluations;
nominal3 uses 2,078,568 and agrees with pure3 to `9.68e-16` relative and pure8
to `2.25e-9`. The Gauss3 observer extends the original observer in exactly two
places: accept order3 and add its canonical nodes/weights. The source bridge
and original source/build remain available for review.

A separate adaptive one-dimensional integration of guard-domain area uses no
tensor-cell partitions or density calls. Saved native weights at orders2/3/4
agree to `5.24e-11`, `1.11e-12`, and `2.39e-14` relative. Native point inversion,
outgoing bounds, threshold, applied cut, registry doubles, alias readback,
loaded-image map, row counts, byte sizes, and weighted sums are checked per
vector/chunk. Empty shifted support is a zero-call regression. A fresh pure density review samples retained nominal2/3/4 rows
across all chunks and checks the actual native densities without a new native
call; its receipt records the sampled count and maximum discrepancy. Full Jacobians,
JVP and VJP are checked in five fresh isolated processes with native code,
subprocesses and reference-artifact reads blocked; the worst scaled operator
discrepancy is `7.94e-15`. Four focused tests include an independent analytic
constant-density outgoing measure and its moving-cut/NSV derivatives.

The native FD receipt records two central steps for every selected coordinate
under the original `3e-5` gate. The final frozen qualification receipt records
the resulting maximum discrepancy and acceptance counts. These are bounded
profile qualifications, not a domain-wide error bound or model uncertainty.

Every heavy unit holds the shared blocking `out/full-port-heavy.lock`, emits
20-second progress, atomically checkpoints matching source/input/artifact
identities, and yields a two-second handoff. Initial measured 250k-node chunks
cost less than one native second; the subsequent bounded 1M-node Gauss3 pilot
cost 1.55 seconds per large chunk. FD chunks plan at most 1M nodes, have a
1.3M safety cap, and retain at least 23% call headroom under a 120-second
native timeout; full-vector geometry is capped at 12M nodes. Completed node
records are losslessly archived with both original and compressed hashes.
Resume validates cached science and archives before reusing it.

Reproduction entry points are `pilot_susav2_mec_domain.py`,
`build_susav2_mec_domain_reference.py`,
`build_susav2_mec_domain_gauss3_reference.py`,
`validate_susav2_mec_domain_native.py`,
`validate_susav2_mec_domain_gauss3.py`,
`validate_susav2_mec_domain_fd.py`,
`validate_susav2_mec_domain_isolated.py`, and
`review_susav2_mec_domain_guard_measure.py` under `scripts/`. Earlier immutable
science predates the early failure-status correction; its exact source bridge
must be applied for saved review rather than rerunning old controllers against
a changed source identity.
