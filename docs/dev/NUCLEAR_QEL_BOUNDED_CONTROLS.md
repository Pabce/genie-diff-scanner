# Bounded nuclear-control derivative pilots

Current status (9 November 2026): the complete SRC/cutoff raw derivative anchor
is independently accepted. The missing p64 q/phi diagnostic is now complete;
the dense removal momentum derivative gap remains 7.55986e-6 against a 1e-7 gate.
SRC refinements and general nuclear-gradient qualification remain open. See the
[four-campaign report](../../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/REPORT.md).
The earlier pilot and launch records below are retained as historical evidence.

For the retained C12 nu_mu E=0.8 GeV LocalFGM fixture, two radial-measure
checks and five conditional derivative pilots are complete. This establishes
bounded evidence and measured cost; full folded nuclear derivatives remain open.

The physical unnormalized radial measure at fixed R0=1.4 fm is independent of
`pmax`, momentum cutoff, SRC fraction and removal energy. Its exact derivatives
therefore vanish. Merely differentiating normalized weights whose sum is one
does not test that physical normalization.

| Radial rule | Active / allocated nodes | Maximum scaled absolute Z-derivative residual |
| --- | ---: | ---: |
| r4 | 1564 / 15996 | 5.1817466e-7 |
| r8 | 3128 / 31992 | 4.5256596e-15 |

The coarse pmax residual exceeds the selected 3e-7 gate and is retained. The
fine rule passes. Cutoff and SRC radial tangents are exactly zero; every
inactive allocated weight tangent is also zero. The independent readback
checks all allocated arrays and derives the MHO normalization analytically.

Five fixed radii test pmax, cutoff, SRC, removal and radius derivatives with
p32/c24/q32/phi24. All raw value and derivative markers are zero. The r=1.3 fm
case reproduces the existing same-rule derivative anchor to 1.213e-15 scaled
error. These local checks do not establish full-radius convergence or clear
the moving-interface terms needed by the full fold.

Mean warm execution is 19.55 seconds per radius, with a maximum of 24.88 seconds
in this sample. A naive 1564-radius extrapolation is 8.49 hours before transport
and refinements; it is not a measured full-run cost. No full nuclear-gradient
run or new native finite difference was launched. The c24 pilot is distinct
from the c16 form-factor stage-A anchor.

Evidence: [root acceptance](../../audit/continuous-campaign-2026-11-02/radial-nuclear-controls-review/acceptance.json),
[independent readback](../../audit/continuous-campaign-2026-11-02/radial-nuclear-controls-review/pilot-result.json),
[bounded summary](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/nuclear-controls-bounded-pilot-v2/summary.json).

The three full measure-array JSON originals are retained as lossless gzip files.
On a fresh checkout, restore missing files with
`python audit/continuous-campaign-2026-11-02/radial-nuclear-controls-review/restore_measure_arrays.py --restore`.
The helper verifies exact hashes and refuses to overwrite divergent originals.

## Forward differentiation cost pilot

A separate two-radius pilot reproduced all five saved conditional nuclear
derivatives using one SRC direction and a three-direction pmax/removal/radius
Jacobian. It completed in 44.97 active seconds, with four outputs, six compiled
evaluations and twelve tangent directions. Maximum value discrepancy was
1.67e-15 relative and maximum parameter/value-scaled derivative discrepancy
was 7.60e-16. All raw markers remain zero; no reference science was repeated.

Within the retained fixed histogram membership, the cutoff derivative equals
`-alpha*(1-alpha)/[(1/kF-1/cutoff)*cutoff^2]` times the SRC derivative. This
coefficient depends on radius and must stay inside the complete radial sum.
This exact local dependency reduction does not remove moving pmax/removal
interfaces or certify full-radius convergence.

Measured warm positive-join/tail times were 4.48/2.39 seconds for SRC and
10.00/7.06 seconds for the three remaining directions. The corresponding
two-radius extrapolations are 1.82 and 4.16 hours for full r4 passes, before
refinements and interfaces. They are not measured full-run performance.
Observed process lifetime memory peaks were 665 and 718 MB.

[Independent forward-pilot acceptance](../../audit/continuous-campaign-2026-11-02/radial-nuclear-forward-review/acceptance.json)
retains the full component comparisons, raw markers, timing scope and source
identity. Complete nuclear gradients and full-tune qualification remain open.

## Remaining forward comparisons

The three remaining saved N1 radii now reproduce all five conditional derivative
columns with six forward evaluations and twelve tangent directions. They cost
37.62 active seconds out of 180 allowed. Together with the prior two radii, the
maximum value discrepancy is 1.67e-15 relative and maximum scaled derivative
discrepancy is 1.18e-14. All raw markers are zero. The original two points and
reverse references were reused without new evaluations.

The independent review compares the scalar evaluator and captured physical
inputs, reconstructs the radius-dependent cutoff derivative, and verifies every
output, request and budget receipt. This establishes five-radius AD-mode
equivalence, not fullfold convergence or moving-interface qualification.
[Five-radius acceptance](../../audit/continuous-campaign-2026-11-02/radial-nuclear-forward-bridge-review/acceptance.json).

## SRC/cutoff launch snapshot (2026-11-03)

The full r4/p32/c24/q32/phi24 SRC/cutoff pass was released on 2026-11-03.
It retains the scalar forward graph, including live Gaussian nodes and weights,
and imports four exact saved grid vectors. The off-grid 1.3 fm case is preserved
separately. The radius-dependent cutoff coefficient remains inside the sum.

The three-hour active-compute cap includes 28.62 seconds conservatively charged
for earlier SRC requests; each lock unit is capped at 120 seconds. The sampled
1.82-hour estimate is not measured full-run performance. Atomic per-radius
checkpoints and a one-shot supervisor preserve progress. This is an unrefined
two-control anchor; pmax/removal/radius derivatives, interfaces, derivative
refinements and native fullfold checks remain separate.
[Launch review](../../audit/continuous-campaign-2026-11-02/radial-SRC-release/acceptance.json).

## Saved transport diagnostics and the next nuclear-control step

The fixed-radius PMR3 columns are pmax, removal offset and physical radius r;
r is not R0. Their full finite-rule composition is
sum(dw*F + w*(F_parameter + F_r*dr)). A continuous bulk-plus-interface formula
is a separate composition. Adding interface jumps to complete finite transport
would double count boundary motion. The accepted R0 Leibniz boundary reference
remains separate from the raw finite-rule R0 tangent.

Root independently recomputed constant, squared-radius and unit-step transport
from saved N0 arrays with 70-digit Decimal arithmetic, without model, AD, density
or native calls. The original weights and tangents were unchanged. The r4 smooth
r-squared residuals are approximately -5.47e-8 and +1.63e-7 for pmax/removal;
r8 reduces them to approximately 1.86e-14 and 1.99e-13. Moving unit-step tests
agree with saved continuous interface coefficients to 8.83e-8 relative at r4
and about floating-point precision at r8. These support the shell-motion
mechanism, but do not prove accuracy or continuity of the actual response.

Five saved PMR3 timings imply a roughly 3.92-hour branch-weighted r4 planning
estimate, and roughly 7.85 hours at r8 before interfaces and refinement. These
are not timing bounds or launch budgets. Four vectors match the exact r4 grid;
none match r8. The historical PMR3 request charge is 53.97 seconds. A full PMR3
run is not released. The next source review and bounded pilot address one
histogram-activation interface and one positive-removal cap interface, before
choosing a full finite-rule or separate continuous bulk/interface operator.
[Independent saved-transport acceptance](../../audit/continuous-campaign-2026-11-02/radial-nuclear-closure-plan-review/acceptance.json).

## Local activation and cap interface probe

The I0 probe completed exactly eight new primal evaluations using the unchanged
p32/c24/q32/phi24 conditional response. It used 13.0751 active seconds, performed
no AD or native calls, and returned value/raw markers zero at every point.
Offsets of 0.00094483665 and 0.00047241832 fm stayed inside the adjacent cells.

At the sampled activation interface, the signed left-minus-right gap changes
from 6.48314e-15 to 7.38068e-15 as the offset halves. The linear extrapolation is
8.27822e-15, or 7.69537e-5 of the local value. At the sampled cap, the gap changes
from -2.44893e-15 to -1.22446e-15; its linear extrapolation is 2.64951e-21,
or 2.46157e-11 of the local value. The first trend warrants a jump-refinement
check; the second is consistent with a gap dominated by the finite offset.
Neither two-offset result proves a physical limit, global continuity, or a
complete derivative. The saved weighted products concern only these sampled
interfaces. They must not be added to a complete finite-rule transport result.

No full PMR3 or scalar P1/M1 calculation was released by this probe. Momentum
rule and offset refinement remain to be assessed before such a decision.
[Independent I0 acceptance](../../audit/continuous-campaign-2026-11-02/radial-interface-I0-review/acceptance.json).

The reviewed follow-up plan reuses all eight I0 values. It proposes four new
p32 values at quarter offsets and eight p64 values at half/quarter offsets,
separating offset refinement from momentum-rule refinement. Six scalar pmax
and removal directional passes would follow only if the local readiness and
raw-marker checks pass. They measure fixed-radius equivalence and cost at two
saved PMR3 reference radii; they do not provide the radial transport term or a
sum over interfaces. The proposed 240-second budget includes the 13.0751 seconds
already spent on the reused I0 values. The bounded pilot is released after independent source, cache and budget review.
Any full PMR3/scalar grid remains unreleased.

The new timing inventory also corrects an earlier warm-label assumption: the
11.1549-second r=1.3 bridge request was cold and had no warm repeat. Excluding it
from the warm-only mean gives a 3.622-hour stratified r4 PMR3 planning forecast.
The earlier mixed forecast remains historical evidence; neither is a timing
bound or a released full-run budget.
[Reviewed follow-up plan](../../audit/continuous-campaign-2026-11-02/radial-interface-followup-review/plan-review.json).


## Completed I1 and scalar pilot

The bounded follow-up reused all eight I0 values and completed twelve new
primals plus six scalar directional passes. It used 72.9368 charged active
seconds including 13.0751 historical I0 seconds; new primal and scalar stages
used 28.2386 and 31.6231 seconds. Every value and raw gradient marker was zero.

The sampled momentum-rule changes are at most 2.33965e-9 relative. The refined
activation jump estimate is 8.27821e-15 and the cap estimate is 3.51914e-22;
the latter is 3.26951e-12 of the sampled local value. Offset and momentum
refinements pass the declared local contribution-scaled readiness checks.
These remain local estimates, without global interface or limiting-jump proof.

The scalar pmax/removal primals exactly match their saved PMR3 references, with
maximum parameter/value-scaled derivative difference 9.54504e-16. Dense repeats
are bit-identical. However, their summed warm time is 10.8920 seconds versus
10.0003 seconds for combined PMR3 at the dense sample, and 5.7227 versus 7.0565
seconds in the tail. Separate scalar passes have no established general speed
advantage, so two full scalar grids are not released. The next source review
addresses combined pmax/removal/physical-radius transport, radial refinement
and the separately defined continuous interface calculation.

No native calculation, full grid, full derivative or tune qualification follows
from this pilot. [Independent I1 and scalar acceptance](../../audit/continuous-campaign-2026-11-02/radial-interface-followup-review/acceptance.json).

The next source-reviewed preparation is a four-anchor p64 PMR3 pilot, preserving
the full live pmax/removal/physical-radius factory. Five calls would produce
four outputs, including one dense cold/warm repeat; a proposed 240-second cap
includes all 53.9715 historical PMR3 seconds. Conditional refinement and local
weight/node transport are checked separately. Root reconstructed the saved
four-anchor terms with 70-digit Decimal arithmetic. Full r4/r8 grids, angular
refinement and global interface coverage remain separate, unreleased work.
[PMR3 next-plan review](../../audit/continuous-campaign-2026-11-02/radial-interface-followup-review/PMR3-plan-review.json).


## P64 conditional derivative refinement failed

The four-anchor pilot completed all five PMR3 passes in 104.4466 new active
seconds, or 158.4181 seconds including the separately identified historical
reference charge. The dense cold/warm repeat was bit-identical and all raw
markers were zero. Values passed the 3e-7 gate (maximum change 2.07117e-8),
but derivative refinement failed the declared 1e-7 parameter/value-scaled gate.
Removal changes at indices 3, 1342 and 1343 were 7.55811e-6, 4.18626e-7 and
1.71381e-7; physical-radius change at index 1342 was 7.46039e-6. Pmax passed
at all four points, and the tail point passed all three derivative checks.

Root independently reconstructed every local bulk, weight and node-transport
term using 70-digit Decimal arithmetic. These are per-node diagnostics; small
weighted changes do not override conditional failures or bound a complete
gradient. Full PMR3 grids remain blocked pending diagnosis of momentum and
angular/support sensitivity. No gate was relaxed and no larger run followed.
[Independent failed-refinement acceptance](../../audit/continuous-campaign-2026-11-02/radial-PMR3-P64-review/acceptance.json).


## Dense removal orientation diagnostic

Two new conditional removal JVPs at index 3 doubled orientation order from
24 to 48 at momentum orders 32 and 64, retaining q32/phi24 and all live
removal-dependent geometry. The physical-radius tangent was zero for this
conditional check. Both evaluations completed with raw marker zero in
39.3478 new active seconds; the cumulative historical charge was 270.7027s.

The scaled momentum difference changed from 7.55811e-6 to 7.55750e-6;
the signed interaction was +6.51425e-19, or 6.05788e-10 on the declared scale.
The two orientation shifts were 1.61739e-10 and 7.67528e-10. Thus this
orientation doubling does not explain the failed momentum derivative gate.
It does not settle q/phi quadrature, eigensystem derivative accuracy, or the
separate prejoin physical-radius failure. Full nuclear derivative grids remain
blocked. Root independently recomputed the signed differences with 70-digit
Decimal arithmetic and verified the saved source, budget and completion links.
[Independent orientation diagnostic](../../audit/continuous-campaign-2026-11-02/radial-M1-orientation-review/acceptance.json).


## Dense removal finite-difference diagnostic

Eight new pure primals at index 3 tested removal steps of 1e-6 and 5e-7 GeV
separately at momentum orders 32 and 64, retaining c24/q32/phi24 and the
original live conditional function. Both central differences use the actual
represented input spacing. No new AD, nominal baseline, repeat or native
evaluation was made. All raw markers were zero.

At p32, the two value-scaled FD/AD differences were 2.97058e-11, 1.76866e-11; the step change was 1.20192e-11.
At p64, the two value-scaled FD/AD differences were 4.0011e-11, 5.20302e-11; the step change was 1.20192e-11.

New active work was 20.103658s, with 290.806367s cumulative historical charge.
The independently recomputed 70-digit Decimal differences support the saved
finite-rule AD at this point. They do not remove the p32-to-p64 refinement
failure or establish convergence of the continuous derivative. The next
bounded diagnostic is q/phi refinement; full grids and prejoin physical-radius
qualification remain blocked. Richardson values are diagnostics, not bounds.
[Independent removal FD review](../../audit/continuous-campaign-2026-11-02/radial-removal-FD-review/acceptance.json).


## Partial dense Q2/azimuth refinement

The p32 conditional removal corner at c24/q64/phi48 completed with raw marker
zero. Its derivative changed by +1.822071784108452e-18, or +1.6944243717382721e-9
on its own reference scale; its relative value change was 1.8901459969290133e-12
using independent Decimal subtraction. The saved floating ratio diagnostic differs
by 8.70e-18 absolute from that last number, a recorded roundoff distinction.

The p64 request reached its 60-second execution deadline without a durable
result or intra-JAX checkpoint. This is an execution timeout, not a physics
failure. The completed p32 cost was 43.04615645902231s; the interrupted request
and cleanup cost 60.10571079200599s. All 103.1518672510283 new active seconds
are retained in the cumulative 393.95823379349895s charge. The worker was killed
and reaped before releasing the shared lock. Original caps and artifacts remain
unchanged, with no automatic retry.

At this partial checkpoint the refined momentum difference and interaction were
unavailable. The later continuation below reuses the exact p32 artifact with its
original identity and evaluates only missing p64. Full nuclear grids and
prejoin physical-radius qualification remain blocked.
[Independent partial Q2/azimuth review](../../audit/continuous-campaign-2026-11-02/radial-M1-qphi-review/acceptance.json).


At the 3 November preparation checkpoint, the missing-p64 continuation was frozen
as preparation only. It retained the original p32 artifact and all 393.95823379349895s of historical attempted work,
and proposed one p64 JVP with a separately reviewed 120s new budget. No execution
authorization or launch was issued before the user's wrap-up request; detailed
root execution-release review was pending at that checkpoint.
[Original preparation checkpoint](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/nuclear-M1-qphi-p64-continuation-v1/READY.json).

## Completed SRC campaign review

All 1,564 nodes are complete and independently checked against the
frozen inputs, cache receipts and active-compute budgets. The weighted value is
1.1946367110057785e-10; charged active work was 10272.414500 seconds.
This is the complete two-control SRC/cutoff anchor; gradient refinements remain open.
The review made zero new numerical evaluations and retained all raw markers.
This does not establish joint finest-rule, native fullfold derivative or tune qualification.
[Independent SRC completion review](../../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/SRC/acceptance.json).

## Completed dense q/phi diagnostic (9 November 2026)

The separately authorized missing-p64 continuation completed one removal JVP at
p64/c24/q64/phi48 and r=0.6697202237296183 fm in 42.8736 new active seconds,
within its 120-second cap. Original p32 provenance and all 393.9582 historical
seconds were retained; cumulative charged work is 436.8318 seconds. No repeat,
baseline or native evaluation was made. All raw markers are zero.

On the p32 own-reference scale, the momentum derivative gap is 7.55985675e-6,
compared with 7.55811042e-6 before q/phi refinement; both exceed the 1e-7 gate.
The signed interaction is -1.74632668e-9. The individual scaled q/phi shifts
are +1.69442437e-9 at p32 and -5.19023083e-11 at p64. The refined value change
is 3.74403e-9 relative, below the 3e-7 value gate. Both own-reference scales
give the same decisions. Independent 70-digit Decimal arithmetic confirms the
signed quantities, and 115 pinned files and the complete receipt chain pass.

Together with the earlier orientation check, this shows that the tested angular
doublings do not explain the dense removal momentum sensitivity. Earlier FD
evidence supports each finite-rule AD result, without establishing continuous
derivative convergence. A source and saved-evidence review of momentum nodes,
weights and removal-dependent support should guide the next bounded test.
The separate prejoin physical-radius failure remains open. Full nuclear grids
remain blocked; no further campaign was launched.
[Completed diagnostic report](../../audit/continuous-campaign-2026-11-02/radial-M1-qphi-p64-execution-review/REPORT.md),
[independent acceptance](../../audit/continuous-campaign-2026-11-02/radial-M1-qphi-p64-execution-review/acceptance.json).

## Momentum measure diagnosis (9 November 2026)

The source review found live removal dependence in the clipping cap, shared
normalization and Gaussian rule. Two constructor-only JVPs at p32 and p64
passed independent per-piece polynomial moments and their derivatives through
degree 63. Maximum absolute moment error was 1.86e-15; maximum derivative
error scaled by 0.1 GeV was 2.55e-15. The fixed lower-piece nodes, normalization
tangents, acceptance and removal correlation also passed. The cap and q0/Pauli
join lie inside native bins 367 and 263, away from a clipping-cell crossing.

This check used 1.4053 active seconds, with zero cross-section or native calls.
It supports the tested measure functionals and their sensitivities; it does not
establish convergence of the nonpolynomial response. The original 7.55986e-6
scaled cross-section derivative gap remains unresolved against its 1e-7 gate.

The following bounded design separated explicit removal response, moving-node and
changing-weight contributions at the same p32/p64 rules. It reuses the saved
momentum arrays/tangents and requires reproduction of the saved complete
values/derivatives before attribution. No response decomposition or larger grid
had been launched at that checkpoint. [Source and measure report](../../audit/continuous-campaign-2026-11-02/radial-momentum-source-review/REPORT.md)
and [two-order proposal](../../audit/continuous-campaign-2026-11-02/radial-momentum-source-review/next-test.json).

## Completed response attribution (9 November 2026)

The authorized p32/p64 attribution completed 192 conditional nodes and 384
directional applications in 135.5860 active seconds against a 240-second cap.
All 25 units closed; the maximum held interval was 6.67584 seconds against 30.
Both orders reproduce their saved values and removal derivatives: independent
70-digit readback gives maximum discrepancies 4.02e-16 relative and 1.43e-16
scaled, respectively. All raw markers are zero.

The scaled p64-minus-p32 changes are -7.56060e-6 for explicit removal response,
-3.40808e-5 for node motion, and +3.40815e-5 for weight motion. The latter two
nearly cancel, leaving +7.45782e-10. Almost all of the explicit response change
comes from below the fixed q0/Pauli join at p=0.2640314652 GeV. The upper-piece
complete derivative changes by only about -4.92e-24 in derivative units.

Thus the failed 1e-7 momentum-gradient gate is localized to resolution of the
fixed-momentum removal response in the lower piece for these two rules. Both
orders sample an orientation-panel transition there, with p64 bracketing it
between 0.16359855 and 0.16969688 GeV. Its root identity and causal relevance
remain to be established. The next source/saved-data step is to identify that
transition and assess a live support-aligned momentum split. No new full grid,
continuum derivative proof or native/tune qualification follows.
[Completed attribution report](../../audit/continuous-campaign-2026-11-02/radial-removal-attribution-review/REPORT.md),
[independent acceptance](../../audit/continuous-campaign-2026-11-02/radial-removal-attribution-review/acceptance.json).


## Support-aligned removal and radius qualification

The [completed 24-case tranche](../../audit/continuous-campaign-2026-11-09/removal-support-tranche/REPORT.md) identifies the forward recoil-ceiling entry at p=0.1685492280 GeV and implements the opt-in `pauli-forward` momentum partition. All dense/nearby p32-p64 and dense two-step FD gates pass. The dense scaled removal gap falls from 7.55986e-6 to 1.97e-12. Default primals and derivatives remain bit-identical to the archived source. Total new active numerical cost is 758.234s, below the 1800s cap. The full vertex fold, separate prejoin-radius failure and native/tune derivative qualification remain open. Other radius inputs still require checks for native kF fill crossings.

The [30-case prejoin-radius continuation](../../audit/continuous-campaign-2026-11-09/parallel-tranche/prejoin/REPORT.md) adds an opt-in `q0-forward` momentum split on the q₀-controlled side of the join. All 31 momentum-refinement, two-step radius-FD and retained-value gates pass at the failing radius and two nearby anchors, including the zero-join postjoin case. The center scaled radius gap falls from 7.46e-6 to 1.12e-10 against the unchanged 1e-7 gate. Default and earlier `pauli-forward` paths remain bit-identical on the regression matrix. This closes the bounded prejoin case; general branch coverage, full radial/native derivative qualification and complete tunes remain open.
