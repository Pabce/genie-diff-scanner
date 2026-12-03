# Alvarez–Ruso finite lepton bins

`coherent_ar_integrals.integral` integrates the separate ordinary-chart
outgoing-lepton projection over total lepton energy and cosine. Its result is
GeV^-2 per nucleus, with a leading component axis. It is a finite integral,
not a bin average or literal `COHXSecAR::Integral`.

The first numerical profile accepts only wholly supported forward boxes.
The native rectangular x/y support is proved conservatively over the whole
box: the x-upper inequality is convex in outgoing energy, and the minimum Q²
at the largest cosine supplies a sufficient lower-x bound. The wrapper's
physical masses and the direct model's fm^-1 masses remain distinct. Unsupported
boxes are explicitly unqualified; invalid parameters remain invalid even for
an empty bin. Valid empty bins return physical zero.

Both pairs of bin limits, incident energy, all density parameters and optical
wave preparation remain in the graph. The owning pion-angle integration keeps
its three phase-shifted azimuths and live Delta polar cuts. Outer Gaussian rules
are explicit inputs. Each required child status propagates, raw numerical
errors are NaN, and raw gradients remain unqualified.

Four analytic tests pass using a supplied polynomial child, covering the exact
measure and all five coordinate derivatives, component-axis totals, malformed
inputs at empty support, child failures and the bounded support proof. The numerical qualification below is separate from those analytic tests.

The [bounded numerical seal](../../audit/full-port-execution-2026-10-31/coherent-ar/finite-bin-seal-v5/seal.json) qualifies two C12 positive-muon CC/NC profiles at
E=1 GeV, El=[.645,.655] GeV and cos(theta_l)=[cos(.125),cos(.115)]. It reuses the
unchanged native projection observer with fresh wrapper states at every outer
point. The initial outer2/polar16 → outer3/polar32 NC comparison matches native
values within 1.50e-13 and refines values by 1.18e-6, but fails the unchanged
all-five-coordinate gradient refinement gate: 1.01e-3 versus 3e-6. That
[failed profile](../../audit/full-port-execution-2026-10-31/coherent-ar/finite-bin-pilot-v2/comparison-0.json)
is retained. The outer3/polar32 → outer4/polar48 continuation passes NC gradient refinement
(1.72e-6), but CC remains above the same gate at 7.23e-6, despite native value
agreement within 9.06e-14. The 4/48 → 5/64 continuation further reduces CC gradient refinement to 3.88e-6,
but still misses the unchanged 3e-6 gate; value refinement is 2.16e-9. Both
complete 5/64 rules were reused in a separate 5/64 → 7/96 comparison. Complete source and native-receipt identities are
verified before reuse; no density formula or acceptance gate changes. The final
5/64 → 7/96 comparison passes both currents: value refinement ≤4.07e-10 and
all-five-coordinate gradient refinement ≤1.16e-6 at the unchanged 3e-6 gate.

All five incident-energy/bin-bound coordinates pass two native central steps
per current (20 checks), with maximum scaled discrepancy 1.94e-6 at the
unchanged 3e-5 gate. The seal checks 44 native vectors / 2,108 rows, including
the complete reused 5/64 vectors. Two isolated native-free proofs pass raw
JVP and all five VJP components, with original current/optical fields rebuilt
inside the differentiated graph and no reference-file assets. Four analytic
tests remain the separate measure/status evidence.

This qualifies exactly these two bins, fixed internal constants and the ordinary
noncollinear azimuth convention. Arbitrary bin geometry, all flavors, full total
and tune dispatch remain open. Numerical refinements are empirical acceptance
checks, not rigorous error estimates. The original three refinement failures,
an initial source-hash preflight failure and a seal-only wrong-test-log-path
assumption are preserved; their recovery reused intact science.
