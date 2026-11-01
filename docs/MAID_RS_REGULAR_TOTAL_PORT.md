# RS-provider MAID regular fresh P33 total

The first completed profile is `DirectAS-RSOriginal`, with a free proton and
electron or free neutron and positron at 4 GeV, for `P33(1232)` only. The
existing pure JAX [`regular_total`](../src/diff_xsec/models/maid_integrals.py)
integrates the selected RS-provider owning density in `dW dQ²`. The result is
in GeV⁻² per free hit. `DirectAS` describes the longitudinal-response route;
the selected helicity source is `RSOriginal`, with the `RSLab` convention.

The checked profile uses MAIDW2, PionOnly running width, a live DR `Wcut`,
separate density-resonance masses and the native helicity pole mass. The
sufficient domain requires the physical pion threshold above native `Wmin`,
the pion pseudothreshold at or below native `Wmin`, the density pole above
the physical pion threshold, and `Wcut` below native `Wmax`. The configured
Q² floor must dominate the massive kinematic lower bound and leave a positive
upper interval. Outside this certificate the raw result remains unqualified;
malformed inputs remain invalid. General raw gradient status is unqualified
and the numerical error field is NaN.

The native reference is a fresh owning-density integral under explicitly
resolved `G21_11m_00_000`. Its Gaussian rule and its separate adaptive rule both
call the unchanged linked native `XSec`. The adaptive rule uses the owning
geometry, reports its error/status/evaluation count, and must pass the error
budget without reaching the cap. These comparisons do not qualify the
literal cached `MAIDRESXSecFast::Integral` or its numerical defaults.

The [selected-profile seal](../audit/full-port-execution-2026-10-31/maid/integral-rs-original-seal-v1/seal.json)
binds the native source, binary, loaded images, active XML membership and
precedence, exact request/output bytes, and the following checks:

- All 20 selected-consumer XML coordinates at two native finite-difference
  steps: maximum scaled discrepancy `3.618e-8` against a `2e-5` gate.
- Pure rule `(20,32)` to `(32,48)`: value refinement `2.000e-9` and all-20
  gradient refinement `1.496e-7`.
- Two independent native adaptive tolerances for each target: maximum
  pure/adaptive discrepancy `1.011e-8`; all four statuses, error budgets and
  evaluation caps pass.
- Two isolated native-free value/JIT/JVP/VJP proofs, with all 20 coordinates
  checked against the saved full Jacobian.

The 20 coordinates comprise four owning model controls, six P33 resonance
controls, and five provider controls for each hit species. Some have zero
partials within this particular PionOnly/P33 profile; native readbacks and
finite differences retain those dispositions. The other 72 represented
resonance coordinates are source-inactive for the selected P33 state. Their
count is not a claim about other resonances or configurations.

The [source review](../audit/full-port-execution-2026-10-31/review-maid-rs-integrals/result.json)
checks the unchanged integration body against the ordinary hardened observer
and the nested RS provider export against its point observer. The shared
regular-domain tests and pion-pseudothreshold guard retain their earlier
qualified identity.

The other three RS selectors, massive charged-lepton totals, other resonances,
resonance sums, nuclear totals, outgoing-lepton bins, arbitrary boundary and
physical-mass derivatives remain separate work. Their developing campaigns
do not extend this seal.

The [independent saved-result review](../audit/full-port-execution-2026-10-31/review-maid-rs-integral-results/result.json)
verifies the 92 native vectors and 172 rows, all 40 derivative checks, both
refinements, four adaptive comparisons and both isolated operator arrays
against the exact fine-rule Jacobian. No additional selector, resonance or
cached-integrator scope is inferred.
