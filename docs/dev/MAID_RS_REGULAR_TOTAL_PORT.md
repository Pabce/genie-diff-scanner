# RS-provider MAID regular fresh P33 total

Four named profiles now have bounded closure: `DirectAS-RSOriginal`,
`DirectAS-RSOriginalP33`, `RSOriginalP33` and `RSOriginalP33-QStar`, each with a
free proton and electron or free neutron and positron at 4 GeV, for
`P33(1232)` only. The
existing pure JAX [`regular_total`](../../src/genie_diff_scanner/models/maid_integrals.py)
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

The [selected-profile seal](../../audit/full-port-execution-2026-10-31/maid/integral-rs-original-seal-v1/seal.json)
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

The [source review](../../audit/full-port-execution-2026-10-31/review-maid-rs-integrals/result.json)
checks the unchanged integration body against the ordinary hardened observer
and the nested RS provider export against its point observer. The shared
regular-domain tests and pion-pseudothreshold guard retain their earlier
qualified identity.

The additional profiles have separate immutable seals, using the same regular
geometry and acceptance gates:

| Profile | Native FD maximum | All-20 gradient refinement | Seal |
|---|---:|---:|---|
| DirectAS-RSOriginalP33 | 3.608e-8 | 1.496e-7 | [record](../../audit/full-port-execution-2026-10-31/maid/integral-rs-direct-p33-seal-v1/seal.json) |
| RSOriginalP33 | 6.644e-8 | 1.551e-7 | [record](../../audit/full-port-execution-2026-10-31/maid/integral-rs-p33-seal-v1/seal.json) |
| RSOriginalP33-QStar | 7.878e-8 | 1.584e-7 | [record](../../audit/full-port-execution-2026-10-31/maid/integral-rs-p33-qstar-seal-v1/seal.json) |

Each additional seal checks 92 native vectors/172 integral rows, 40 two-step
XML comparisons, four independent adaptive comparisons and two actual full
20-coordinate isolated operators. Together the four profiles cover 368 native
vectors/688 integral rows, 160 stencil comparisons and eight isolated proofs.
The two direct-AS profiles use the direct longitudinal response; the other
two retain the RS P33 response route, with the named RSLab or QStar provider
convention. These distinctions and separate provider/density masses remain
explicit in every native header.

Massive charged-lepton totals, other resonances, resonance sums, nuclear
composition, outgoing-lepton bins, arbitrary boundary and physical-mass
derivatives require separate receipts. In particular, none of these four
seals qualifies the cached native total.

The [independent saved-result review](../../audit/full-port-execution-2026-10-31/review-maid-rs-integral-results/result.json)
verifies the 92 native vectors and 172 rows, all 40 derivative checks, both
refinements, four adaptive comparisons and both isolated operator arrays
against the exact fine-rule Jacobian. No additional selector, resonance or
cached-integrator scope is inferred.

An independent [saved-result review of the three additional profiles](../../audit/full-port-execution-2026-10-31/review-maid-rs-integral-results/extended-v1/result.json)
checks their 276 native vectors, 120 finite-difference comparisons, twelve
adaptive comparisons and six complete 20-coordinate isolated operators.
