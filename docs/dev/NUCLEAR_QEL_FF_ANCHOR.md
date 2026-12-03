# Complete nuclear QE form-factor derivative anchor

Current status (9 November 2026): complete B momentum, D angular and C64 radial
all42 refinement checks passed; the SRC/cutoff anchor is also complete. See the
[four-campaign report](../../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/REPORT.md).
Joint finest-rule, generic nuclear-gradient and full-tune qualification remain open.
The sections below retain the original A/pilot and launch snapshots.

## Original A anchor and pilot evidence

The retained C12 nu_mu E=0.8 GeV LocalFGM fixture now has all 42 form-factor
and prefactor derivatives over all 1564 radii at r4/p32/c16/q32/phi24.
The complete value is 1.1946367110058565e-10 GeV^-2 per nucleus, reproducing
the accepted same-rule value. This accepts a complete raw derivative anchor;
full numerical refinement and gradient-accuracy qualification remain open.

Independent `math.fsum` reconstruction of all 42 weighted gradients agrees
with the saved high-precision sum to 1.06e-19 on the parameter/value scale.
The overall cross-section-scale derivative is exact at the reported precision,
and the analytic Cabibbo derivative agrees to 1.24e-17 scaled error. All1564
raw value and derivative markers are zero. The complete pass used 4909 seconds
of active compute across 196 units, with source-bound atomic node checkpoints.

Five matched radii were evaluated at each of two separate stronger rules:

| Pilot | Active seconds | Largest value change | Largest scaled derivative change |
| --- | ---: | ---: | ---: |
| p64; other axes unchanged | 37.38 | 2.0712e-8 | 2.4075e-8 |
| c32/q64/phi48; r4/p32 unchanged | 106.47 | 2.2644e-12 | 3.1857e-11 |

These ten point/rule results used twelve reverse evaluations and no native
finite differences. All raw markers are retained and zero. The full completed
ranking confirms that radius index 3 (0.6697202237296183 fm), already sampled,
has the largest weighted contribution for every one of the 42 derivative
components. This is useful for planning, but does not bound the unsampled
refinement contributions or replace a full folded derivative refinement.

The momentum and angular pilots are separate; no joint stronger rule or r8
gradient result is implied. Nuclear-control gradients, native owning Integral
equivalence and full-tune qualification remain distinct work. The earlier
failed queue attempts and their saved-only recovery are preserved.

Evidence: [root acceptance](../../audit/continuous-campaign-2026-11-02/radial-ff-review/acceptance.json),
[complete anchor readback](../../audit/continuous-campaign-2026-11-02/radial-ff-review/full-A-result.json),
[sampled refinement readback](../../audit/continuous-campaign-2026-11-02/radial-ff-review/refinement-pilot-result.json).

## B launch snapshot (2026-11-03)

The complete r4/p64/c16/q32/phi24 pass was released on 2026-11-03. It reuses
five scalar vectors with exact evaluator, input and runtime matches and computes
the remaining 1559 radii. All 42 components are retained. The active-compute cap
is four hours, including 37.38 seconds charged for the cached pilot; each held
lock unit is capped at 240 seconds. Atomic per-radius checkpoints and a one-shot
launchd supervisor preserve progress across chat interruptions.

The active controller is `ff-gradient-full-B-controller-v2`; its external
`execution-safe-stop-v4` bridge matches the full Python/controller argv and
confirms worker exit before releasing the coordinator. The original preparation
receipt remains historical. [Launch review](../../audit/continuous-campaign-2026-11-02/radial-ff-B-release/acceptance.json)
and [current campaign state](../../audit/continuous-campaign-2026-11-02/CURRENT_STATE.json)
identify the live execution. Full B completion and gradient accuracy are pending.

## Private local angular-adjoint speedup pilot

An audit-only prototype differentiates the unchanged angular integral within
each active momentum/orientation contribution, then accumulates those gradients
with the original weights. Root AST projection verifies that the complete primal
calculation, preflight, active conditions, checkpoint wrappers, reductions and
final status handling remain unchanged. PHYSICAL_ZERO does not erase a valid
derivative. This proof is scoped to the retained valid form-factor neighborhood.

At radii 0.6697202237296183 and 9.471259464006941 fm, r4/p32/c32/q64/phi48,
both values exactly match the saved reverse-mode references. The largest
parameter/value-scaled difference among all 42 derivatives is 4.20e-16; analytic
scale/Cabibbo checks are below 1.87e-16. All raw markers are zero. Three candidate
evaluations, including one cold/warm repeat, used 19.92 active seconds; no old
reference or native calculation was repeated.

Warm times were 7.23 and 3.77 seconds versus the saved 20.61 and 10.30 seconds,
or 2.85 and 2.73 times faster. The cold first evaluation took 8.42 seconds and
observed process lifetime peak memory was 461 MB. A two-anchor full-grid planning
projection is 2.93 hours, versus 8.32 hours from the same two old references;
neither is measured full-grid performance. The older five-anchor estimate was
8.19 hours and has a different sampling basis.

Gradient addition order differs, so old reverse vectors are comparison evidence,
not exact caches for the new evaluator. Full fine-angular execution is being
prepared separately; derivative accuracy and full-tune qualification remain open.
[Independent pilot acceptance](../../audit/continuous-campaign-2026-11-02/radial-local-adjoint-review/acceptance.json).

## D launch snapshot (2026-11-03)

The private local-adjoint evaluator was released for all 1564 radii at
r4/p32/c32/q64/phi48 on 2026-11-03. Two exact pilot vectors are reused and all
19.92 pilot seconds are charged against the four-hour active-compute cap. The
remaining 1562 radii run in sequences of at most eight, capped at 120 seconds
per held compute slot, with atomic per-node checkpoints and 20-second progress.

Each value/status is checked against the saved complete fine-angular run. The
five old reverse-mode angular vectors remain equivalence references, not cache
imports. The first eight fresh vectors passed, with all raw markers zero and
maximum relative primal discrepancy 2.23e-16; that unit used 66.23 seconds.
This establishes a working bounded launch, not completion or gradient accuracy.

Final readback will independently fold all 42 columns, check analytic prefactors
and compare against A. Comparison with B is explicitly between separate angular
and momentum refinements. If B is not yet sealed, only the saved readback waits;
successful D science is never replayed for that dependency.
[Static launch acceptance](../../audit/continuous-campaign-2026-11-02/radial-ff-D-release/acceptance.json).

## C64 local-adjoint pilot and measured radial-run budget

The unchanged private local-angular-adjoint evaluator was checked at p64/c16/q32/phi24
on two saved r4 anchors and two exact pure-r8 nodes across the retained transition.
All four primals exactly match their saved references. The two r4 all42 comparisons
have a largest parameter/value-scaled difference of 4.74e-16; analytic scale and
Cabibbo checks are below 1.08e-16. All four raw gradient markers are zero. There is
no independent full derivative reference at the two new r8 nodes.

Five evaluations, including one cold/warm repeat, used 15.02 active seconds. Warm
times ranged from 1.81 to 3.47 seconds; the two matched old reverse evaluations were
2.16 and 2.23 times slower. Observed process lifetime peak memory was 451 MB.
No old reference or native calculation was repeated.

The proposed complete C64 run uses all 3,128 saved pure-r8 radii and p64 primal/status
references. Only the two exact new r8 derivative vectors can be imported, leaving
3,126 fresh radii; all 15.02 pilot seconds remain charged. The measured maximum warm
time times all fresh radii is 3.01 hours. Adding 35 percent active headroom, 60 seconds
of startup allowance and the whole pilot charge, then rounding upward to 15 minutes,
gives a proposed 15,300-second cap. This is a planning envelope, not a timing bound.
Units remain at most 120 active seconds and eight sequential scalar requests.

The pure r4 and r8 measures have no exact binary64 radius overlap; their coordinates
also differ slightly from the native-exported measures. C64 will isolate radial
order against completed B using the same p64 inner rule. C32 remains unexecuted.
Full-run release is separate from this pilot acceptance; no derivative-accuracy or
full-tune qualification follows from the pilot.
[Independent C64 pilot acceptance](../../audit/continuous-campaign-2026-11-02/radial-C64-pilot-review/acceptance.json).

## C64 launch snapshot (2026-11-03)

C64 was released on 2026-11-03 for all 3,128 exact saved pure-r8 nodes at
p64/c16/q32/phi24. Two exact pilot vectors are reused, all 15.02 pilot seconds
remain charged, and 3,126 fresh radii share the existing compute lock. The total
active cap is 15,300 seconds, with at most eight scalar requests and 120 seconds
per unit, atomic checkpoints and meaningful 20-second progress.

Root independently verified the unchanged scalar evaluator and captured inputs,
all saved primal references, exact cache vectors and the reused controller flow.
The first eight fresh vectors passed all saved value/status checks, with largest
relative primal difference 2.23e-16 and raw markers zero. That unit used 28.72
seconds. This establishes a working launch; complete refinement remains pending.

Final readback will independently fold all 42 derivatives, reconstruct the B
fold, check analytic prefactors and compare C64 against B to isolate radial order.
If B is not yet sealed, only saved readback waits; completed C64 science is retained.
[Static C64 launch acceptance](../../audit/continuous-campaign-2026-11-02/radial-ff-C64-release/acceptance.json).

## Completed B campaign review

All 1,564 nodes are complete and independently checked against the
frozen inputs, cache receipts and active-compute budgets. The weighted value is
1.1946367463037654e-10; charged active work was 8285.430832 seconds.
The individual refinement gates passed.
The review made zero new numerical evaluations and retained all raw markers.
This does not establish joint finest-rule, native fullfold derivative or tune qualification.
[Independent B completion review](../../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/B/acceptance.json).

## Completed C64 campaign review

All 3,128 nodes are complete and independently checked against the
frozen inputs, cache receipts and active-compute budgets. The weighted value is
1.1946367455866345e-10; charged active work was 8206.536726 seconds.
The individual refinement gates passed.
The review made zero new numerical evaluations and retained all raw markers.
This does not establish joint finest-rule, native fullfold derivative or tune qualification.
[Independent C64 completion review](../../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/C64/acceptance.json).

## Completed D campaign review

All 1,564 nodes are complete and independently checked against the
frozen inputs, cache receipts and active-compute budgets. The weighted value is
1.194636711004471e-10; charged active work was 12219.189063 seconds.
The individual refinement gates passed.
The review made zero new numerical evaluations and retained all raw markers.
This does not establish joint finest-rule, native fullfold derivative or tune qualification.
[Independent D completion review](../../audit/continuous-campaign-2026-11-02/four-campaign-completion-review/D/acceptance.json).
