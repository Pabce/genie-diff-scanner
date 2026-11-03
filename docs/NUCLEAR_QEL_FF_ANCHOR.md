# Complete nuclear QE form-factor derivative anchor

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

Evidence: [root acceptance](../audit/continuous-campaign-2026-11-02/radial-ff-review/acceptance.json),
[complete anchor readback](../audit/continuous-campaign-2026-11-02/radial-ff-review/full-A-result.json),
[sampled refinement readback](../audit/continuous-campaign-2026-11-02/radial-ff-review/refinement-pilot-result.json).

## Full momentum derivative refinement B in progress

The complete r4/p64/c16/q32/phi24 pass was released on 2026-11-03. It reuses
five scalar vectors with exact evaluator, input and runtime matches and computes
the remaining 1559 radii. All 42 components are retained. The active-compute cap
is four hours, including 37.38 seconds charged for the cached pilot; each held
lock unit is capped at 240 seconds. Atomic per-radius checkpoints and a one-shot
launchd supervisor preserve progress across chat interruptions.

The active controller is `ff-gradient-full-B-controller-v2`; its external
`execution-safe-stop-v4` bridge matches the full Python/controller argv and
confirms worker exit before releasing the coordinator. The original preparation
receipt remains historical. [Launch review](../audit/continuous-campaign-2026-11-02/radial-ff-B-release/acceptance.json)
and [current campaign state](../audit/continuous-campaign-2026-11-02/CURRENT_STATE.json)
identify the live execution. Full B completion and gradient accuracy are pending.
