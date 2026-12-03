# Complete angular value refinement of the nuclear QE fold

For the retained C12 nu_mu E=0.8 GeV LocalFGM fixture, the complete1564-radius
value sum now passes the orientation, transfer-angle and azimuth refinement.
The momentum-dependent positive-removal conditional measure, density vertices,
radial order4 and momentum order32 are unchanged.

| Rule r/p/c/q/phi | Cross section, GeV^-2 per nucleus |
| --- | ---: |
| 4/32/16/32/24 | 1.1946367110058565e-10 |
| 4/32/32/64/48 | 1.194636711004471e-10 |

The full-sum relative change is 1.159739e-12, below the
3e-7 diagnostic gate. All1564 required nodes have successful value statuses,
and the normalized radial probability is 0.99999999999999989.
The independent readback verifies node/rule/source identities and the native
radial measure, then reconstructs the sum with `math.fsum`. The package also
retains a separate decimal summation. No native calculations were repeated.

This complements the earlier matched native value and separate momentum64
and radial8 checks. It does not establish joint r8/p64/angular-fine convergence,
integrated gradient accuracy, stochastic owning `Integral` equivalence or a
complete tune. The first42-coordinate FF-gradient pass and bounded nuclear
derivative pilots have their own contracts. Refinement differences are
empirical numerical diagnostics, not rigorous error or model-uncertainty bounds.

The original scientific worker and identity are preserved. The execution-only
controller correction retains all256 durable handoff nodes and records the one
uncheckpointed8-radius unit that was recomputed. Timeout cleanup was corrected
to terminate/reap the worker before releasing the shared compute lock; an
external stop-helper bridge subsequently hardened manual stop ordering without
changing running scientific identities.

Evidence: [root acceptance](../../audit/continuous-campaign-2026-11-02/radial-angular-review/acceptance.json),
[independent complete readback](../../audit/continuous-campaign-2026-11-02/radial-angular-review/value-result.json),
[execution continuation](../../audit/full-port-execution-2026-10-31/nuclear-qel-radial/remaining-angular-controller-v2/final-continuation.json).
