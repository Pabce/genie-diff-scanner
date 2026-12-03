# Nuclear QE radial saved-campaign resume preflight

Preflight reviewed 2026-11-02 before launch. The
[preflight receipt](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/resume-review-v1/review.json)
checks the existing `full-native-refined-v1` campaign.

All 954 identity files, the pinned executable and 102 unique loaded-image hashes
match current disk. All 396 completed node records retain valid request, output
and receipt hashes. Their weighted radial coverage is 0.5061425345066143, not
completion: 1,168 of 1,564 nodes remain. The saved partial native/pure sums are
5.6870641088036414e-11 and 5.6870641107551013e-11.

The original checker is resumable by completed node, but cannot run unchanged
now: `node-396.jsonl` exists without a receipt and contains only 52 of 64 momentum
partial rows, without a terminal integral. Its `assert not output.exists()`
correctly protects that incomplete evidence. A safe resume must first preserve
that node's partial output, log and request in a fresh recovery folder, then
rerun node 396. Completed nodes 0–395 must be reused after receipt validation.
There is no basis for promoting the partial node or restarting the full run.

Completed native subprocess durations total 2,353 s (median 5.88 s/node,
range 5.51–8.48 s). At their mean rate the remaining native work is about
6,940 s (1 h 56 min); the checker's mandatory two-second per-node handoff adds
2,336 s (39 min). Repeated identity hashing and completed-node readback add
unmeasured overhead. A practical serial elapsed estimate is roughly 2 h 40 min
to 3 h, excluding contention for the shared heavy lock. These saved durations
measure elapsed subprocess time, not instrumented CPU usage.

The checker emits periodic progress, releases the shared heavy lock each node,
and checkpoints each successful node. Its scientific scope is a complete
independent order-four radial value projection at p32/c16/q32/phi24 against
immutable pure nodes, with separate saved p64/r8 refinement. Completion alone
would not certify XML gradients or the default owning Integral. Root subsequently authorized recovery and exact resume. The incomplete output
was moved to `resume-recovery-2026-11-02-v1`; its request/log were copied and all
three hashes were verified. The unchanged checker initially ran in process group 13218;
that folder records its exact command, log and stop procedure in `process.json`.
Startup validates/replays the 396 prior receipts and may temporarily report a
lower `progress.json` count while reconstructing the in-memory prefix; the valid
per-node checkpoints remain intact. Its two-second handoffs also apply during
that replay, adding about 13 minutes before new work. No source or identity was
changed.


## Native-only continuation

The original serialized coordinator was superseded on 2026-11-02 at 12:15 UTC
by an explicitly reviewed [scheduling-only continuation](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/resume-concurrent-native-v1/review.json).
Hardware inspection found 15 CPU cores, 48 GiB memory, 82% reported free memory
and one active JAX worker using approximately one core and 3.8 GiB RSS.
During the continuation, `out/full-port-native-radial.lock` permitted one native
radial subprocess to advance alongside the unchanged shared JAX/native queue.
All 1,262 completed nodes and their receipts were preserved byte-for-byte;
there was no incomplete native output at the switch. The original native
requests, commands, scientific identity, runtime checks and numerical gates
are unchanged. The wrapper validates cached runtime images against an identity
that is hashed before replay, before each new native call and at finalization;
it avoids redundant library hashing and handoff sleeps for completed nodes.
Eight exact scheduling/bookkeeping edits reverse to the original checker.

Process group 45384 has completed and exited normally. There is no active
radial worker to stop. Its [process receipt](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/resume-concurrent-native-v1/process.json)
records the source bridge, launcher, original output directory and log.
The old group 13218 is stopped. Native closure and gradient qualification remain
separate from this execution change.

The [complete independent readback](../../audit/continuous-campaign-2026-11-02/radial-review/acceptance.json) now accepts all 1,564 matched nodes. XML gradients, other-axis full refinement and owning Integral remain separate.
